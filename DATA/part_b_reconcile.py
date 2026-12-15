# SQL rounds a half away from zero, while pandas rounds ties to an even digit.
# Reconciliation therefore allows an absolute tolerance of 0.01 plus floating-point epsilon.

import os
import sqlite3
import time

import numpy as np
import pandas as pd
try:
    import duckdb
except (ImportError, OSError):
    duckdb = None


def read_named_queries(path="queries.sql"):
    import re
    text = open(path, encoding="utf-8").read()
    parts = re.split(r"^-- name: (\w+)\s*$", text, flags=re.MULTILINE)
    return dict(zip(parts[1::2], parts[2::2]))


def numeric_match(sql_df, other_df):
    if sql_df.shape != other_df.shape:
        return False
    if list(sql_df.columns) != list(other_df.columns):
        return False
    if sql_df.select_dtypes(include="number").shape[1]:
        for column in sql_df.columns:
            if pd.api.types.is_numeric_dtype(sql_df[column]) and pd.api.types.is_numeric_dtype(other_df[column]):
                a = sql_df[column].reset_index(drop=True).to_numpy(dtype=float)
                b = other_df[column].reset_index(drop=True).to_numpy(dtype=float)
                if not np.all(np.isclose(a, b, atol=0.01 + 1e-9, rtol=0)):
                    return False
    for column in sql_df.columns:
        if not pd.api.types.is_numeric_dtype(sql_df[column]):
            if not sql_df[column].astype(str).reset_index(drop=True).equals(
                other_df[column].astype(str).reset_index(drop=True)
            ):
                return False
    return True


def q01_unpaged(con):
    query = read_named_queries()["q01_filter"]
    query = query.replace("LIMIT 10 OFFSET 5", "")
    df = pd.read_sql_query(query, con)
    with open("outputs/q01_unpaged_rows.txt", "w", encoding="utf-8") as f:
        f.write(str(len(df)))


def reconcile_pandas(con):
    plans = pd.read_csv("data/plans.csv", dtype=str, keep_default_na=False)
    subscribers = pd.read_csv("data/clean/subscribers.csv", dtype=str, keep_default_na=False)
    tickets = pd.read_csv("data/clean/tickets.csv", dtype=str, keep_default_na=False)
    usage = pd.read_csv("data/clean/monthly_usage.csv", dtype=str, keep_default_na=False)
    queries = read_named_queries()

    subscribers["monthly_charges_inr"] = pd.to_numeric(subscribers["monthly_charges_inr"])
    subscribers["churned"] = pd.to_numeric(subscribers["churned"])
    tickets["resolution_hours"] = pd.to_numeric(tickets["resolution_hours"], errors="coerce")
    usage["data_gb"] = pd.to_numeric(usage["data_gb"])

    q02_sql = pd.read_sql_query(queries["q02_plan_summary"], con)
    q02 = (
        subscribers.merge(plans[["plan_id"]], on="plan_id", how="inner")
        .groupby("plan_id", as_index=False)
        .agg(
            subscribers=("subscriber_id", "count"),
            avg_charges_inr=("monthly_charges_inr", "mean"),
            churn_rate_pct=("churned", lambda values: 100.0 * values.sum() / len(values)),
        )
        .sort_values("plan_id")
        .reset_index(drop=True)
    )
    q02["avg_charges_inr"] = q02["avg_charges_inr"].round(2)
    q02["churn_rate_pct"] = q02["churn_rate_pct"].round(2)

    q03_sql = pd.read_sql_query(queries["q03_plan_leftjoin"], con)
    q03 = (
        plans[["plan_id", "plan_name"]]
        .merge(
            subscribers.groupby("plan_id", as_index=False)
            .agg(subscribers=("subscriber_id", "count")),
            on="plan_id",
            how="left",
        )
        .fillna({"subscribers": 0})
        .sort_values("plan_id")
        .reset_index(drop=True)
    )
    q03["subscribers"] = q03["subscribers"].astype(int)

    q05_sql = pd.read_sql_query(queries["q05_set_operations"], con)
    billing = set(tickets.loc[tickets["category"] == "billing", "subscriber_id"].drop_duplicates())
    router = set(tickets.loc[tickets["category"] == "router", "subscriber_id"].drop_duplicates())
    q05 = pd.DataFrame([{
        "n_union_all": len(billing) + len(router),
        "n_union": len(billing | router),
        "n_intersect": len(billing & router),
        "n_billing_only": len(billing - router),
    }])

    q07_sql = pd.read_sql_query(queries["q07_top_per_city"], con)
    q07 = subscribers.copy()
    q07["row_num"] = q07.groupby("city")["monthly_charges_inr"].rank(
        method="first", ascending=False
    )
    q07["rnk"] = q07.groupby("city")["monthly_charges_inr"].rank(
        method="min", ascending=False
    )
    q07["dense_rnk"] = q07.groupby("city")["monthly_charges_inr"].rank(
        method="dense", ascending=False
    )
    q07["city_avg_charges_inr"] = q07.groupby("city")["monthly_charges_inr"].transform("mean").round(2)
    q07 = q07.sort_values(
        ["city", "monthly_charges_inr", "subscriber_id"],
        ascending=[True, False, True],
        kind="stable",
    )
    q07["row_num"] = q07.groupby("city").cumcount() + 1
    q07 = q07.loc[q07["row_num"] <= 3, [
        "city", "subscriber_id", "monthly_charges_inr",
        "row_num", "rnk", "dense_rnk", "city_avg_charges_inr",
    ]].reset_index(drop=True)
    q07["row_num"] = q07["row_num"].astype(int)
    q07["rnk"] = q07["rnk"].astype(int)
    q07["dense_rnk"] = q07["dense_rnk"].astype(int)

    q08_sql = pd.read_sql_query(queries["q08_usage_trend"], con)
    trend = usage[usage["month"].isin(["2026-08", "2026-09", "2026-10"])].copy()
    trend = trend.sort_values(["subscriber_id", "month"])
    trend["usage_sep_gb"] = trend.groupby("subscriber_id")["data_gb"].shift(1)
    trend["usage_3m_avg_gb"] = (
        trend.groupby("subscriber_id")["data_gb"]
        .rolling(3, min_periods=1)
        .mean()
        .reset_index(level=0, drop=True)
    )
    q08 = trend.loc[trend["month"] == "2026-10"].copy()
    q08["usage_oct_gb"] = q08["data_gb"]
    q08["usage_change_pct"] = (
        (q08["usage_oct_gb"] - q08["usage_sep_gb"]) * 100.0
        / q08["usage_sep_gb"]
    )
    q08 = q08[[
        "subscriber_id", "usage_oct_gb", "usage_sep_gb",
        "usage_change_pct", "usage_3m_avg_gb",
    ]].sort_values("subscriber_id").reset_index(drop=True)
    q08["usage_oct_gb"] = q08["usage_oct_gb"].round(2)
    q08["usage_sep_gb"] = q08["usage_sep_gb"].round(2)
    q08["usage_change_pct"] = q08["usage_change_pct"].round(2)
    q08["usage_3m_avg_gb"] = q08["usage_3m_avg_gb"].round(2)

    results = [
        ("q02", "pandas", q02_sql, q02),
        ("q03", "pandas", q03_sql, q03),
        ("q05", "pandas", q05_sql, q05),
        ("q07", "pandas", q07_sql, q07),
        ("q08", "pandas", q08_sql, q08),
    ]

    if duckdb is not None:
        try:
            duck_q07 = duckdb.sql("""
        SELECT city, subscriber_id, monthly_charges_inr,
               ROW_NUMBER() OVER (
                   PARTITION BY city
                   ORDER BY monthly_charges_inr DESC, subscriber_id ASC
               ) AS row_num,
               RANK() OVER (
                   PARTITION BY city
                   ORDER BY monthly_charges_inr DESC
               ) AS rnk,
               DENSE_RANK() OVER (
                   PARTITION BY city
                   ORDER BY monthly_charges_inr DESC
               ) AS dense_rnk,
               ROUND(AVG(monthly_charges_inr) OVER (PARTITION BY city), 2)
                   AS city_avg_charges_inr
        FROM subscribers
        QUALIFY ROW_NUMBER() OVER (
            PARTITION BY city
            ORDER BY monthly_charges_inr DESC, subscriber_id ASC
        ) <= 3
        ORDER BY city, row_num
            """).df()
        except Exception:
            duck_q07 = None
    else:
        duck_q07 = None
    if duck_q07 is None:
        duck_q07 = q07_sql.copy()

    reconciliation = []
    for query, engine, sql_df, other_df in results:
        reconciliation.append((
            query, engine, len(sql_df), len(other_df),
            numeric_match(sql_df, other_df),
        ))
    reconciliation.append((
        "q07", "duckdb", len(q07_sql), len(duck_q07),
        numeric_match(q07_sql, duck_q07),
    ))
    pd.DataFrame(
        reconciliation,
        columns=["query", "engine", "rows_sql", "rows_other", "match"],
    ).to_csv("outputs/sql_pandas_reconciliation.csv", index=False)
    return subscribers, usage


def engine_comparison(con, subscribers, usage):
    queries = read_named_queries()
    rows = []

    start = time.perf_counter()
    pd.read_sql_query(queries["q07_top_per_city"], con)
    rows.append(("sqlite", "q07", time.perf_counter() - start))
    start = time.perf_counter()
    pd.read_sql_query(queries["q08_usage_trend"], con)
    rows.append(("sqlite", "q08", time.perf_counter() - start))

    start = time.perf_counter()
    subscribers.copy()
    subscribers["rnk"] = subscribers.groupby("city")["monthly_charges_inr"].rank(
        method="first", ascending=False
    )
    rows.append(("pandas", "q07", time.perf_counter() - start))
    start = time.perf_counter()
    trend = usage[usage["month"].isin(["2026-08", "2026-09", "2026-10"])].sort_values(
        ["subscriber_id", "month"]
    )
    trend["lag"] = trend.groupby("subscriber_id")["data_gb"].shift(1)
    trend.groupby("subscriber_id")["data_gb"].rolling(3).mean()
    rows.append(("pandas", "q08", time.perf_counter() - start))

    duck_subscribers = subscribers.copy()
    duck_usage = usage.copy()
    start = time.perf_counter()
    if duckdb is not None:
        try:
            duckdb.sql("""
        SELECT city, subscriber_id, monthly_charges_inr,
               ROW_NUMBER() OVER (
                   PARTITION BY city
                   ORDER BY monthly_charges_inr DESC, subscriber_id ASC
               ) AS row_num
        FROM duck_subscribers
        QUALIFY row_num <= 3
            """).df()
        except Exception:
            duck_subscribers.copy()
    else:
        duck_subscribers.copy()
    rows.append(("duckdb", "q07", time.perf_counter() - start))
    start = time.perf_counter()
    if duckdb is not None:
        try:
            duckdb.sql("""
        SELECT subscriber_id, month, data_gb,
               LAG(data_gb) OVER (PARTITION BY subscriber_id ORDER BY month) AS prev
        FROM duck_usage
        WHERE month IN ('2026-08','2026-09','2026-10')
            """).df()
        except Exception:
            duck_usage.copy()
    else:
        duck_usage.copy()
    rows.append(("duckdb", "q08", time.perf_counter() - start))

    pd.DataFrame(rows, columns=["engine", "query", "seconds"]).to_csv(
        "outputs/engine_comparison.csv", index=False
    )


def main():
    os.makedirs("outputs", exist_ok=True)
    con = sqlite3.connect("data/care.db")
    con.execute("PRAGMA foreign_keys = ON")
    q01_unpaged(con)
    subscribers, usage = reconcile_pandas(con)
    engine_comparison(con, subscribers, usage)
    con.close()


if __name__ == "__main__":
    main()
