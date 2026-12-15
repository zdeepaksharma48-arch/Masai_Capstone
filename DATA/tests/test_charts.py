import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

from charts import chart_city_bar, chart_corr_heatmap, chart_resolution_hist


def test_city_bar_title_has_a_digit_and_axis_starts_at_zero():
    fig = chart_city_bar(pd.read_csv("data/clean/tickets.csv"))
    try:
        ax = fig.axes[0]
        assert any(character.isdigit() for character in ax.get_title())
        assert ax.get_ylim()[0] == 0
        assert ax.get_legend() is None
    finally:
        plt.close(fig)


def test_resolution_histogram_title_has_a_digit_and_multiple_bars():
    fig = chart_resolution_hist(pd.read_csv("data/clean/tickets.csv"))
    try:
        ax = fig.axes[0]
        assert any(character.isdigit() for character in ax.get_title())
        assert len(ax.patches) > 5
    finally:
        plt.close(fig)


def test_corr_heatmap_title_has_a_digit():
    fig = chart_corr_heatmap(pd.read_csv("outputs/subscriber_features.csv"))
    try:
        ax = fig.axes[0]
        assert any(character.isdigit() for character in ax.get_title())
    finally:
        plt.close(fig)
