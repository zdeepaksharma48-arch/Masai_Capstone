import os
import sqlite3
import pandas as pd


DB_PATH = "data/care.db"


def connect():
    con = sqlite3.connect(DB_PATH)
    con.execute("PRAGMA foreign_keys = ON")
    return con


def load_frame(con, table, df, columns):
    placeholders = ",".join(["?"] * len(columns))
    con.executemany(
        "INSERT INTO " + table + " (" + ",".join(columns) + ") VALUES (" + placeholders + ")",
        df[columns].itertuples(index=False, name=None),
    )


def constraint_test(con, test, action):
    con.execute("SAVEPOINT constraint_test")
    try:
        action()
        con.execute("ROLLBACK TO constraint_test")
        con.execute("RELEASE constraint_test")
        return False, ""
    except sqlite3.IntegrityError as exc:
        message = str(exc)
        con.execute("ROLLBACK TO constraint_test")
        con.execute("RELEASE constraint_test")
        return True, message


def main():
    os.makedirs("data", exist_ok=True)
    os.makedirs("outputs", exist_ok=True)
    if os.path.exists(DB_PATH):
        os.remove(DB_PATH)

    con = connect()
    con.executescript(open("schema.sql", encoding="utf-8").read())

    plans = pd.read_csv("data/plans.csv", dtype=str, keep_default_na=False)
    load_frame(con, "plans", plans, ["plan_id", "plan_name", "line", "monthly_price_inr", "data_cap_gb"])

    subscribers = pd.read_csv("data/clean/subscribers.csv", dtype=str, keep_default_na=False)
    subscriber_columns = [
        "subscriber_id", "name", "phone", "city", "plan_id", "contract",
        "tenure_months", "monthly_charges_inr", "support_calls_30d",
        "autopay", "signup_date", "cancellation_reason",
        "retention_offer_declined", "churned",
    ]
    sub_rows = subscribers[subscriber_columns].copy()
    sub_rows["support_calls_30d"] = pd.to_numeric(sub_rows["support_calls_30d"]).astype(int)
    sub_rows["autopay"] = sub_rows["autopay"].map({"Yes": 1, "No": 0})
    sub_rows["signup_date"] = sub_rows["signup_date"].replace("", None)
    sub_rows["cancellation_reason"] = sub_rows["cancellation_reason"].replace("", None)
    load_frame(con, "subscribers", sub_rows, subscriber_columns)

    agents = pd.read_csv("data/agents.csv", dtype=str, keep_default_na=False)
    load_frame(con, "agents", agents, ["agent_id", "agent_name", "city", "hours_before", "hours_after"])

    tickets = pd.read_csv("data/clean/tickets.csv", dtype=str, keep_default_na=False)
    ticket_columns = [
        "ticket_id", "subscriber_id", "created_at", "category", "channel",
        "priority", "city", "agent_id", "resolution_hours", "text",
    ]
    ticket_rows = tickets[ticket_columns].copy()
    ticket_rows["resolution_hours"] = ticket_rows["resolution_hours"].replace("", None)
    load_frame(con, "tickets", ticket_rows, ticket_columns)

    usage = pd.read_csv("data/clean/monthly_usage.csv", dtype=str, keep_default_na=False)
    load_frame(con, "monthly_usage", usage, ["subscriber_id", "month", "data_gb"])
    con.commit()

    tables = ["plans", "subscribers", "agents", "tickets", "monthly_usage"]
    counts = [(table, con.execute("SELECT COUNT(*) FROM " + table).fetchone()[0]) for table in tables]
    pd.DataFrame(counts, columns=["table", "rows"]).to_csv("outputs/db_counts.csv", index=False)

    test_results = []
    existing_phone = subscribers.iloc[0]["phone"]

    def fk_plan():
        con.execute(
            "INSERT INTO subscribers "
            "(subscriber_id,name,phone,city,plan_id,contract,tenure_months,"
            "monthly_charges_inr,support_calls_30d,autopay,signup_date,"
            "cancellation_reason,retention_offer_declined,churned) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            ("T_SPLAN", "Test User", "9999999999", "Delhi", "P99", "one-year",
             12, 499, 0, 1, None, None, 0, 0),
        )

    def duplicate_pk():
        con.execute(
                    "INSERT INTO subscribers "
                    "(subscriber_id,name,phone,city,plan_id,contract,tenure_months,"
                    "monthly_charges_inr,support_calls_30d,autopay,signup_date,"
                    "cancellation_reason,retention_offer_declined,churned) "
                    "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    ("S0001", "Duplicate", "9999999998", "Delhi", "P01", "one-year",
                     12, 299, 0, 1, None, None, 0, 0))

    def duplicate_phone():
        con.execute(
                    "INSERT INTO subscribers "
                    "(subscriber_id,name,phone,city,plan_id,contract,tenure_months,"
                    "monthly_charges_inr,support_calls_30d,autopay,signup_date,"
                    "cancellation_reason,retention_offer_declined,churned) "
                    "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    ("T_PHONE", "Test User", existing_phone, "Delhi", "P01", "one-year",
                     12, 299, 0, 1, None, None, 0, 0))

    def null_name():
        con.execute(
                    "INSERT INTO subscribers "
                    "(subscriber_id,name,phone,city,plan_id,contract,tenure_months,"
                    "monthly_charges_inr,support_calls_30d,autopay,signup_date,"
                    "cancellation_reason,retention_offer_declined,churned) "
                    "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    ("T_NAME", None, "9999999997", "Delhi", "P01", "one-year",
                     12, 299, 0, 1, None, None, 0, 0))

    def fk_subscriber():
        con.execute(
            "INSERT INTO tickets (ticket_id,subscriber_id,created_at,category,channel,priority,city,agent_id,resolution_hours,text) "
            "VALUES (?,?,?,?,?,?,?,?,?,?)",
            ("T_TEST", "S9999", "2026-01-01", "billing", "app", "Low", "Delhi", "A01", 10, "test"),
        )

    for test, action in [
        ("fk_unknown_plan", fk_plan),
        ("pk_duplicate", duplicate_pk),
        ("unique_phone", duplicate_phone),
        ("not_null_name", null_name),
        ("fk_unknown_subscriber", fk_subscriber),
    ]:
        raised, message = constraint_test(con, test, action)
        test_results.append((test, str(raised).lower(), message))

    con.execute("SAVEPOINT defaults_test")
    con.execute(
        "INSERT INTO subscribers "
        "(subscriber_id,name,phone,city,plan_id,contract,tenure_months,"
        "monthly_charges_inr,autopay,signup_date,cancellation_reason,"
        "retention_offer_declined,churned) "
        "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
        ("T_DEFAULT", "Test User", "9999999996", "Delhi", "P01", "one-year",
         12, 299, 1, None, None, 0, 0),
    )
    defaults = con.execute(
        "SELECT country, support_calls_30d FROM subscribers WHERE subscriber_id='T_DEFAULT'"
    ).fetchone()
    con.execute("ROLLBACK TO defaults_test")
    con.execute("RELEASE defaults_test")
    test_results.append((
        "defaults", "false",
        "country=%s;support_calls_30d=%d" % (defaults[0], defaults[1]),
    ))
    pd.DataFrame(test_results, columns=["test", "raised", "message"]).to_csv(
        "outputs/constraint_tests.csv", index=False
    )
    con.close()


if __name__ == "__main__":
    main()
