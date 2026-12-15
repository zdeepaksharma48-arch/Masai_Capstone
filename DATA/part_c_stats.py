import json
import os

import numpy as np
import pandas as pd
from scipy import stats


METRO_CITIES = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]


def load_closed_tickets():
    tickets = pd.read_csv("data/clean/tickets.csv")
    tickets["resolution_hours"] = pd.to_numeric(
        tickets["resolution_hours"], errors="coerce"
    )
    return tickets.loc[tickets["resolution_hours"].notna()].copy()


def write_descriptives_and_outliers(tickets):
    values = tickets["resolution_hours"]
    q1 = values.quantile(0.25)
    q3 = values.quantile(0.75)
    iqr = q3 - q1
    mean = values.mean()
    population_std = values.std(ddof=0)

    metrics = [
        ("n", len(values)),
        ("mean", mean),
        ("median", values.median()),
        ("std_sample", values.std(ddof=1)),
        ("std_population", population_std),
        ("skew", values.skew()),
        ("q1", q1),
        ("q3", q3),
    ]
    pd.DataFrame(metrics, columns=["metric", "value"]).to_csv(
        "outputs/descriptives.csv", index=False
    )

    outliers = []
    for multiplier in (1.0, 1.5, 3.0):
        upper_fence = q3 + multiplier * iqr
        outliers.append((
            "IQR",
            multiplier,
            int((values > upper_fence).sum()),
        ))
    outliers.append((
        "z_score",
        3,
        int((np.abs((values - mean) / population_std) > 3).sum()),
    ))
    pd.DataFrame(outliers, columns=["method", "parameter", "count"]).to_csv(
        "outputs/outliers.csv", index=False
    )


def write_sampling_and_clt(tickets):
    values = tickets["resolution_hours"]
    population_mean = values.mean()
    population_city_share = tickets["city"].value_counts(normalize=True)
    samples = {
        "srs": tickets.sample(400, random_state=7),
        "stratified": tickets.groupby(
            "city", group_keys=False
        ).sample(frac=400 / len(tickets), random_state=7),
        "convenience": tickets.sort_values(
            ["city", "ticket_id"], kind="stable"
        ).head(400),
    }

    rows = []
    for method, sample in samples.items():
        sample_city_share = sample["city"].value_counts(normalize=True)
        city_tvd = 0.5 * sum(
            abs(
                population_city_share.get(city, 0.0)
                - sample_city_share.get(city, 0.0)
            )
            for city in set(population_city_share.index) | set(sample_city_share.index)
        )
        rows.append((
            method,
            len(sample),
            abs(sample["resolution_hours"].mean() - population_mean),
            city_tvd,
        ))
    pd.DataFrame(
        rows, columns=["method", "n", "mean_error", "city_tvd"]
    ).to_csv("outputs/sampling.csv", index=False)

    rng = np.random.default_rng(42)
    values_array = values.to_numpy()
    means = np.array([
        rng.choice(values_array, size=50, replace=True).mean()
        for _ in range(500)
    ])
    theoretical_se = values.std(ddof=0) / np.sqrt(50)
    clt = {
        "empirical_sd_of_means": float(means.std(ddof=1)),
        "theoretical_se": float(theoretical_se),
        "ratio": float(means.std(ddof=1) / theoretical_se),
        "skew_of_means": float(pd.Series(means).skew()),
        "skew_of_population": float(values.skew()),
    }
    with open("outputs/clt.json", "w", encoding="utf-8") as f:
        json.dump(clt, f, indent=2)


def _t_result(test_id, description, statistic, degrees_freedom, p_value):
    return (
        test_id,
        description,
        float(statistic),
        degrees_freedom,
        float(p_value),
        "reject_H0" if p_value < 0.05 else "fail_to_reject_H0",
    )


def write_hypothesis_tests(tickets):
    resolution = tickets["resolution_hours"]
    test_rows = []

    # T1: one-sample t statistic against 24 hours.
    n = len(resolution)
    t1_stat = (resolution.mean() - 24) / (resolution.std(ddof=1) / np.sqrt(n))
    t1_df = n - 1
    t1_p = 2 * stats.t.sf(abs(t1_stat), t1_df)
    test_rows.append(_t_result(
        "T1", "Closed-ticket mean resolution time differs from 24 hours",
        t1_stat, t1_df, t1_p,
    ))

    # T2: independent weekday/weekend comparison, per the specified pooled df.
    weekday_mask = pd.to_datetime(tickets["created_at"]).dt.dayofweek < 5
    weekday = resolution.loc[weekday_mask]
    weekend = resolution.loc[~weekday_mask]
    n_weekday, n_weekend = len(weekday), len(weekend)
    t2_stat = (
        (weekday.mean() - weekend.mean())
        / np.sqrt(
            weekday.var(ddof=1) / n_weekday
            + weekend.var(ddof=1) / n_weekend
        )
    )
    t2_df = n_weekday + n_weekend - 2
    t2_p = 2 * stats.t.sf(abs(t2_stat), t2_df)
    test_rows.append(_t_result(
        "T2", "Weekday and weekend closed-ticket mean resolution times differ",
        t2_stat, t2_df, t2_p,
    ))

    # T3: paired before/after differences for the same agents.
    agents = pd.read_csv("data/agents.csv")
    differences = agents["hours_before"] - agents["hours_after"]
    n_agents = len(differences)
    t3_stat = differences.mean() / (
        differences.std(ddof=1) / np.sqrt(n_agents)
    )
    t3_df = n_agents - 1
    t3_p = 2 * stats.t.sf(abs(t3_stat), t3_df)
    test_rows.append(_t_result(
        "T3", "Agent mean hours before training differ from hours after training",
        t3_stat, t3_df, t3_p,
    ))

    # T4: one-way ANOVA across four independent city groups.
    groups = [
        tickets.loc[tickets["city"] == city, "resolution_hours"]
        for city in METRO_CITIES
    ]
    t4_stat, t4_p = stats.f_oneway(*groups)
    test_rows.append(_t_result(
        "T4", "Mean closed-ticket resolution time differs across metro cities",
        t4_stat, len(groups) - 1, t4_p,
    ))

    # T5: chi-square independence test on city by ticket channel counts.
    contingency = pd.crosstab(
        tickets.loc[tickets["city"].isin(METRO_CITIES), "city"],
        tickets.loc[tickets["city"].isin(METRO_CITIES), "channel"],
    ).reindex(index=METRO_CITIES, columns=["app", "call", "store"], fill_value=0)
    t5_stat, t5_p, _, _ = stats.chi2_contingency(contingency)
    t5_df = (contingency.shape[0] - 1) * (contingency.shape[1] - 1)
    test_rows.append(_t_result(
        "T5", "Ticket channel mix depends on metro city",
        t5_stat, t5_df, t5_p,
    ))

    pd.DataFrame(
        test_rows,
        columns=["test_id", "description", "statistic", "df", "p_value", "decision"],
    ).to_csv("outputs/hypothesis_tests.csv", index=False)


def write_confidence_intervals(tickets):
    rows = []
    for city in METRO_CITIES:
        values = tickets.loc[tickets["city"] == city, "resolution_hours"]
        n = len(values)
        mean = values.mean()
        margin = stats.t.ppf(0.975, n - 1) * values.std(ddof=1) / np.sqrt(n)
        rows.append((city, n, mean, mean - margin, mean + margin))
    pd.DataFrame(
        rows, columns=["city", "n", "mean", "ci_low", "ci_high"]
    ).to_csv("outputs/confidence_intervals.csv", index=False)


def write_error_rates(tickets):
    values = tickets["resolution_hours"].to_numpy()
    population_mean = values.mean()
    rows = []
    for true_mean, sample_size in ((24, 40), (28, 40), (24, 160), (28, 160)):
        shifted_values = values + (true_mean - population_mean)
        rng = np.random.default_rng(11)
        critical = stats.t.ppf(0.975, sample_size - 1)
        rejections = 0
        for _ in range(2000):
            sample = rng.choice(shifted_values, size=sample_size, replace=True)
            statistic = (
                (sample.mean() - 24)
                / (sample.std(ddof=1) / np.sqrt(sample_size))
            )
            if abs(statistic) > critical:
                rejections += 1
        rows.append((true_mean, sample_size, rejections / 2000))
    pd.DataFrame(
        rows, columns=["true_mean", "sample_size", "rejection_rate"]
    ).to_csv("outputs/error_rates.csv", index=False)


def main():
    os.makedirs("outputs", exist_ok=True)
    tickets = load_closed_tickets()
    write_descriptives_and_outliers(tickets)
    write_sampling_and_clt(tickets)
    write_hypothesis_tests(tickets)
    write_confidence_intervals(tickets)
    write_error_rates(tickets)


if __name__ == "__main__":
    main()
