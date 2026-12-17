"""make_plots.py - draws the six graphs saved in outputs/plots. Each graph has one line under it explaining it."""
import calendar
import os

import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap

from data_cleaning import FEATURES, group_average
from alert_models import MISSED_DAY_COST

NAMES = {"pm25": "PM2.5 (µg/m³)", "wind_speed": "Wind speed (km/h)", "humidity": "Humidity (%)"}
TEAL, ORANGE = "#0084b0", "#db6a12"  # Normal = teal, Alert = orange
VIOLET, GOLD = "#7a5bd0", "#b5892a"  # the two cities
TEAL_GREY_RED = LinearSegmentedColormap.from_list("corr", [TEAL, "#efefef", "#c8452a"])

sns.set_theme(style="whitegrid", rc={"grid.color": "#e7e7e7", "axes.edgecolor": "#c2c2c2"})


def save(fig, folder, filename, title, meaning):
    """Add the title and interpretation, save the plot, and return the interpretation."""
    fig.suptitle(title, fontweight="bold")
    fig.supxlabel(meaning, fontsize=9, color="#666666")
    fig.tight_layout()
    fig.savefig(os.path.join(folder, filename), dpi=150)
    plt.close(fig)
    return f"{filename}: {meaning}"


def plot_distributions(df, folder):
    fig, axes = plt.subplots(1, 3, figsize=(12, 4.2))
    for ax, name in zip(axes, FEATURES):
        sns.histplot(df[name], bins=40, color=TEAL, ax=ax)
        ax.set(xlabel=NAMES[name], ylabel="Number of readings")
    mean, median = df["pm25"].mean(), df["pm25"].median()
    return save(fig, folder, "1_distributions.png", "Distribution of the three features",
                f"PM2.5 has a long right tail: its mean ({mean:.1f}) is above its median ({median:.1f}), "
                "so the median is the safer fill value.")


def plot_heatmap(df, folder):
    corr = df[FEATURES].rename(columns=NAMES).corr()
    fig, ax = plt.subplots(figsize=(8, 5.5))
    sns.heatmap(corr, annot=True, fmt=".2f", vmin=-1, vmax=1, cmap=TEAL_GREY_RED,
                linewidths=2, ax=ax, cbar=False)  # the numbers are in the squares
    ax.tick_params(axis="y", rotation=0)
    wind, humidity = corr.iloc[0, 1], corr.iloc[0, 2]
    return save(fig, folder, "2_correlation_heatmap.png", "Correlation between the features",
                f"PM2.5 tends to fall when wind rises ({wind:+.2f}) and to rise with humidity ({humidity:+.2f}).")


def plot_scatter(pairs, folder):
    fig, ax = plt.subplots(figsize=(8, 5.5))
    for label, name, color in [("N", "Normal", TEAL), ("A", "Alert", ORANGE)]:
        part = pairs[pairs["tomorrow"] == label]
        ax.scatter(part["wind_speed"], part["pm25"], s=14, alpha=0.5, color=color, label=name)
    ax.axhline(150, color="#666666", linestyle="--", linewidth=1, label="Alert limit (150)")
    ax.set(xlabel=NAMES["wind_speed"], ylabel=NAMES["pm25"])
    ax.legend(title="Tomorrow's label", markerscale=2)
    wind = group_average(pairs, "tomorrow")["wind_speed"]
    return save(fig, folder, "3_pm25_vs_wind.png", "PM2.5 against wind speed, coloured by label",
                f"Smog builds up in calm air: average wind is {wind['A']:.1f} km/h before Alert days "
                f"and {wind['N']:.1f} km/h before Normal days.")


def plot_alerts_per_month(df, folder):
    # Some months appear in more years than others, so show the average for one city in one month
    years, months = df["date"].dt.year.rename("year"), df["date"].dt.month.rename("month")
    alerts = (df["label"] == "A").groupby([df["station"], years, months]).sum()
    average = alerts.groupby("month").mean()
    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar([calendar.month_abbr[m] for m in average.index], average, color=ORANGE, width=0.7)
    ax.bar_label(bars, fmt="%.1f", color="#191919", fontsize=9)
    ax.grid(False, axis="x")
    ax.set(xlabel="Month", ylabel="Average Alert days per city")
    top = [calendar.month_name[m] for m in average.nlargest(3).index]
    return save(fig, folder, "4_alert_days_per_month.png", "Alert days per month",
                f"Smog is a winter problem: {top[0]}, {top[1]} and {top[2]} have the most Alert days.")


def plot_cities(df, folder):
    fig, ax = plt.subplots(figsize=(9, 5))
    averages = df.groupby(["station", df["date"].dt.month.rename("month")])["pm25"].mean()
    for city, color in zip(sorted(df["station"].unique()), [VIOLET, GOLD]):
        ax.plot(averages[city].index, averages[city], color=color, linewidth=2, marker="o", label=city)
    ax.set_xticks(range(1, 13), calendar.month_abbr[1:])
    ax.set_ylim(bottom=0)
    ax.set(xlabel="Month", ylabel="Mean " + NAMES["pm25"])
    ax.legend(title="City")
    means = group_average(df, "station")["pm25"].sort_values()
    return save(fig, folder, "5_pm25_by_city_and_month.png", "Mean PM2.5 in each city by month",
                f"Overall, {means.index[-1]} ({means.iloc[-1]:.1f}) is more polluted than "
                f"{means.index[0]} ({means.iloc[0]:.1f}).")


def plot_model_errors(table, folder):
    """Two panels, because the two kinds of error have very different sizes."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), sharey=True)
    panels = [("missed_smog_days", "Missed smog days (health harm)"),
              ("false_alerts", "False alerts (needless closures)")]
    for ax, (column, title) in zip(axes, panels):
        bars = ax.barh(table["method"], table[column], color=TEAL, height=0.65)
        ax.bar_label(bars, padding=3, color="#191919", fontsize=9)
        ax.grid(False, axis="y")
        ax.margins(x=0.12)  # room for the value labels
        ax.set(xlabel=title + ", test city-days")
    axes[0].set_ylabel("Method")
    axes[0].invert_yaxis()
    best = table.loc[table["cost"].idxmin(), "method"]
    return save(fig, folder, "6_model_errors.png", "The two kinds of wrong decision",
                f"{best} has the lowest total cost when a missed smog day counts as {MISSED_DAY_COST} false alerts.")


def make_all_plots(df, pairs, table, folder):
    """Make every plot and return the list of interpretations. pairs has the 'tomorrow' column."""
    return [plot_distributions(df, folder), plot_heatmap(df, folder), plot_scatter(pairs, folder),
            plot_alerts_per_month(df, folder), plot_cities(df, folder),
            plot_model_errors(table, folder)]
