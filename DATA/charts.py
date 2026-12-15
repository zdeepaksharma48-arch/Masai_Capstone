import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


METRO_CITIES = ["Bengaluru", "Delhi", "Hyderabad", "Mumbai"]


def chart_city_bar(tickets):
    closed = tickets.copy()
    closed["resolution_hours"] = pd.to_numeric(
        closed["resolution_hours"], errors="coerce"
    )
    closed = closed.dropna(subset=["resolution_hours"])
    means = (
        closed.loc[closed["city"].isin(METRO_CITIES)]
        .groupby("city")["resolution_hours"]
        .mean()
        .reindex(METRO_CITIES)
    )
    fig, ax = plt.subplots()
    ax.bar(means.index, means.values, color="#4472C4")
    highest_city = means.idxmax()
    ax.set_title(
        "%s has the highest mean: %0.1f hours"
        % (highest_city, means.max())
    )
    ax.set_ylabel("Mean resolution hours")
    ax.set_ylim(bottom=0)
    ax.tick_params(axis="x", rotation=20)
    fig.tight_layout()
    return fig


def chart_resolution_hist(tickets):
    values = pd.to_numeric(tickets["resolution_hours"], errors="coerce").dropna()
    fig, ax = plt.subplots()
    ax.hist(values, bins=20, color="#70AD47", edgecolor="white")
    q1 = values.quantile(0.25)
    q3 = values.quantile(0.75)
    threshold = q3 + 1.5 * (q3 - q1)
    flagged = int((values > threshold).sum())
    ax.set_title(
        "%d tickets exceed the %0.1f-hour 1.5-IQR fence"
        % (flagged, threshold)
    )
    ax.set_xlabel("Resolution hours")
    ax.set_ylabel("Ticket count")
    fig.tight_layout()
    return fig


def chart_corr_heatmap(features):
    numeric = features.copy()
    if "autopay" in numeric:
        numeric["autopay"] = numeric["autopay"].map(
            {"Yes": 1, "No": 0}
        ).fillna(pd.to_numeric(numeric["autopay"], errors="coerce"))
    columns = [
        column for column in (
            "tenure_months", "monthly_charges_inr", "support_calls_30d",
            "autopay", "tickets_90d", "avg_resolution_hours",
            "high_priority_tickets", "usage_change_pct", "usage_3m_avg_gb",
            "retention_offer_declined", "churned",
        )
        if column in numeric.columns
    ]
    numeric = numeric[columns].apply(pd.to_numeric, errors="coerce")
    corr = numeric.corr()
    absolute_corr = corr.abs().where(
        np.triu(np.ones(corr.shape), k=1).astype(bool)
    )
    strongest = absolute_corr.stack().idxmax()
    strength = corr.loc[strongest[0], strongest[1]]
    fig, ax = plt.subplots(figsize=(9, 7))
    image = ax.imshow(corr, cmap="coolwarm", vmin=-1, vmax=1, aspect="auto")
    ax.set_xticks(np.arange(len(columns)), labels=columns, rotation=45, ha="right")
    ax.set_yticks(np.arange(len(columns)), labels=columns)
    ax.set_title(
        "Strongest feature correlation: %s / %s = %0.2f"
        % (strongest[0], strongest[1], strength)
    )
    fig.colorbar(image, ax=ax, label="Correlation")
    fig.tight_layout()
    return fig
