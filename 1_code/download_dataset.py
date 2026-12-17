"""download_dataset.py - downloads the air and weather data for Lahore and Faisalabad (Aug 2022 - Nov 2026).

We only had to run this once. It saves data/pakistan_daily.csv (one row per city per day),
which is already in the project, so the rest of the code works without internet.
Data: Open-Meteo.com (CC BY 4.0). Note: these are computer-model values, not real station readings.
Run:  python download_dataset.py
"""
import json
import os
import sys
from urllib.error import URLError
from urllib.parse import urlencode
from urllib.request import urlopen

import pandas as pd

AIR_URL = "https://air-quality-api.open-meteo.com/v1/air-quality"
WEATHER_URL = "https://archive-api.open-meteo.com/v1/archive"
CITIES = {"Lahore": (31.5204, 74.3587), "Faisalabad": (31.4504, 73.1350)}
START, END = "2022-08-05", "2026-11-30"  # PM2.5 begins during 4 August 2022, so 5 August is the first full day
ALERT_LIMIT = 150  # ug/m3, the same limit as Rule 1

MIN_PM25 = 1       # the source has a fault in December 2022: PM2.5 below 1 and NO2 exactly 0 for 60 hours
MIN_HOURS = 18     # a daily mean needs at least 75 % of its 24 hours

RAW_FOLDER = "data/raw"
DAILY_FILE = "data/pakistan_daily.csv"
NEW_NAMES = {"pm2_5": "pm25", "nitrogen_dioxide": "no2",
             "wind_speed_10m": "wind_speed", "relative_humidity_2m": "humidity"}


def download(url, city, variables, filename):
    """Download hourly values for one city, save the raw JSON file and return it as a table."""
    latitude, longitude = CITIES[city]
    options = {"latitude": latitude, "longitude": longitude, "hourly": variables,
               "start_date": START, "end_date": END, "timezone": "Asia/Karachi"}
    if url == WEATHER_URL:
        options["wind_speed_unit"] = "kmh"
    with urlopen(url + "?" + urlencode(options), timeout=120) as response:
        text = response.read().decode("utf-8")
    with open(os.path.join(RAW_FOLDER, filename), "w", encoding="utf-8") as file:
        file.write(text)
    return pd.DataFrame(json.loads(text)["hourly"])


def make_daily(city, air, weather):
    """Join air and weather by hour, then average each day."""
    hourly = air.merge(weather, on="time").rename(columns=NEW_NAMES)
    faulty = hourly["pm25"] < MIN_PM25
    print(f"{city}: {len(hourly)} hours, {hourly.isna().sum().sum()} missing values, "
          f"{hourly['time'].duplicated().sum()} duplicate hours, {faulty.sum()} faulty hours, "
          f"{(hourly['no2'] < 0).sum()} negative NO2 values")
    # Faulty hours are not real air, so treat their air values as missing
    hourly.loc[faulty, ["pm25", "pm10", "no2"]] = None
    # A negative amount of gas is impossible, so leave those hours out of the daily mean
    hourly["no2"] = hourly["no2"].where(hourly["no2"] >= 0)

    day = hourly["time"].str[:10].rename("date")  # "2022-08-05T13:00" -> "2022-08-05"
    groups = hourly.drop(columns="time").groupby(day)
    # Days with too few hours stay empty here. data_cleaning.py fills them with the median.
    daily = groups.mean().where(groups.count() >= MIN_HOURS)
    # Label the unrounded mean. A day with no PM2.5 value gets no label.
    daily["label"] = [None if pd.isna(value) else "A" if value > ALERT_LIMIT else "N"
                      for value in daily["pm25"]]
    daily = daily.round(2).reset_index()
    daily.insert(0, "station", city)
    daily.insert(0, "id", city + "_" + daily["date"])
    return daily


def main():
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    os.makedirs(RAW_FOLDER, exist_ok=True)
    tables = []
    for city in CITIES:
        try:
            air = download(AIR_URL, city, "pm2_5,pm10,nitrogen_dioxide", f"{city.lower()}_air.json")
            weather = download(WEATHER_URL, city, "wind_speed_10m,relative_humidity_2m",
                               f"{city.lower()}_weather.json")
        except (URLError, TimeoutError) as error:
            sys.exit(f"Download failed for {city}: {error}")
        tables.append(make_daily(city, air, weather))
    table = pd.concat(tables)
    table.to_csv(DAILY_FILE, index=False)
    print(f"Saved {len(table)} daily rows to {DAILY_FILE}")
    print(table.groupby("station")["label"].value_counts())


if __name__ == "__main__":
    main()
