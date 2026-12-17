"""week_forecast.py - predicts smog for the next 7 days (chance of smog in % and the amount of PM2.5).

We train it on real sensor readings (sensor_pm25.py) and not on the downloaded dataset,
because the downloaded (modelled) PM2.5 turned out to be much too low in winter.
Run:  python week_forecast.py   (prints how well it did on the newest 20 % of days)
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from download_dataset import ALERT_LIMIT

# US EPA air quality levels for the daily mean PM2.5 (2024 limits)
LEVELS = [(9, "Good"), (35.4, "Moderate"), (55.4, "Unhealthy for sensitive groups"),
          (125.4, "Unhealthy"), (225.4, "Very unhealthy")]
ADVICE = {"Good": "Good day to be outside.", "Moderate": "Fine for most people.",
          "Unhealthy for sensitive groups": "Children and older people should rest more outside.",
          "Unhealthy": "Wear a mask outside.",
          "Very unhealthy": "Stay inside if you can, and wear a mask outside.",
          "Hazardous": "Stay inside and keep windows closed."}
WARN_CHANCE = 0.25  # a missed smog day costs as much as 3 false warnings, so warn from 1 in 4
DAYS_AHEAD = range(1, 8)
INPUTS = ["measured", "model_today", "wind_speed", "humidity"]


def air_level(pm25):
    """Words for an amount of PM2.5."""
    for limit, name in LEVELS:
        if pm25 <= limit:
            return name
    return "Hazardous"


def smog_answer(chance):
    """Turn the chance of smog into a short answer."""
    if chance >= 0.5:
        return "Smog"
    return "Smog possible" if chance >= WARN_CHANCE else "No smog"


def make_pairs(table, days):
    """Join each day with the day that comes `days` later. The weather and model_then belong to the later day."""
    pairs = []
    for _, city in table.groupby("city"):
        city = city.set_index(pd.to_datetime(city["date"])).asfreq("D")  # a missing date becomes an empty row
        later = city.shift(-days)
        pairs.append(pd.DataFrame({
            "date": city["date"], "measured": np.log(city["measured"]), "model_today": np.log(city["model_pm25"]),
            "model_then": np.log(later["model_pm25"]), "wind_speed": later["wind_speed"],
            "humidity": later["humidity"], "answer_date": later["date"], "answer": later["measured"]}))
    return pd.concat(pairs).dropna()


class WeekModel:
    """Predicts PM2.5 and the chance of smog 1 to 7 days ahead.

    Each number of days has its own pair of models: linear regression for the amount and logistic regression
    for the chance. A second pair without model_then is used when the PM2.5 forecast has ended.
    PM2.5 has a long right tail, so the models work with its logarithm.
    """

    def __init__(self):
        self.__models = {}

    def train(self, table):
        table = table[table["source"] == "AirGradient"]  # the same sensors that the live page reads
        for days in DAYS_AHEAD:
            pairs = make_pairs(table, days)
            for inputs in (INPUTS, INPUTS + ["model_then"]):
                amount = LinearRegression().fit(pairs[inputs], np.log(pairs["answer"]))
                chance = make_pipeline(StandardScaler(), LogisticRegression())
                chance.fit(pairs[inputs], pairs["answer"] > ALERT_LIMIT)
                self.__models[days, len(inputs)] = amount, chance, inputs

    def predict(self, pairs, days):
        """Return (amounts, chances) for rows made like make_pairs."""
        size = len(INPUTS) if pairs["model_then"].isna().any() else len(INPUTS) + 1
        amount, chance, inputs = self.__models[days, size]
        return np.exp(amount.predict(pairs[inputs])), chance.predict_proba(pairs[inputs])[:, 1]


def predict_week(means, today, measured, model):
    """Predict the days after today. means has one row per day with the modelled PM2.5, wind and humidity."""
    week = []
    if measured is None or today not in means.index or pd.isna(means.loc[today, "pm25"]):
        return week
    for day in means.index[means.index > today]:
        days = (pd.Timestamp(day) - pd.Timestamp(today)).days
        then = means.loc[day]
        if days not in DAYS_AHEAD or then[["wind_speed", "humidity"]].isna().any():
            continue
        row = pd.DataFrame([{"measured": np.log(measured), "model_today": np.log(means.loc[today, "pm25"]),
                             "model_then": np.log(then["pm25"]), "wind_speed": then["wind_speed"],
                             "humidity": then["humidity"]}])
        amounts, chances = model.predict(row, days)
        week.append({"day": day, "chance": chances[0], "pm25": amounts[0], "answer": smog_answer(chances[0]),
                     "wind_speed": then["wind_speed"], "humidity": then["humidity"]})
    return week


if __name__ == "__main__":  # test on the newest 20 % of the sensor days: python week_forecast.py
    from sensor_pm25 import load_measured
    data = load_measured()
    dates = sorted(data.loc[data["source"] == "AirGradient", "date"].unique())
    cut = dates[int(len(dates) * 0.8)]
    week_model = WeekModel()
    week_model.train(data[data["date"] < cut])
    print(f"Test days from {cut}. Error = mean error in ug/m3; old = the Open-Meteo PM2.5 forecast alone")
    for ahead in DAYS_AHEAD:
        test = make_pairs(data[(data["source"] == "AirGradient") & (data["date"] >= cut)], ahead)
        pm25, risk = week_model.predict(test, ahead)
        real, old = test["answer"], np.exp(test["model_then"])
        smog, warned, winter = real > ALERT_LIMIT, risk >= WARN_CHANCE, test["answer_date"] >= "2026-11-01"
        print(f"{ahead} days: {len(test)} tests, {smog.sum()} smog | error {abs(pm25 - real).mean():.0f} (old "
              f"{abs(old - real).mean():.0f}), Nov-Dec {abs(pm25 - real)[winter].mean():.0f} (old "
              f"{abs(old - real)[winter].mean():.0f}) | missed {(smog & ~warned).sum()} (old "
              f"{(smog & (old <= ALERT_LIMIT)).sum()}), false {(~smog & warned).sum()} (old "
              f"{(~smog & (old > ALERT_LIMIT)).sum()})")
