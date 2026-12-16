"""measured_data.py - PM2.5 measured by real sensors in Lahore and Faisalabad. Free, no API key.

Now and since May 2025: public AirGradient sensors (CC BY-SA 4.0), map-data.airgradient.com
Lahore, September 2022 to March 2025: the US Consulate's monitor, from the OpenAQ archive
Run this file once (needs internet) to make data/measured_daily.csv. The live page learns from that file.
"""
import gzip
import io
import json
import re
from concurrent.futures import ThreadPoolExecutor
from urllib.parse import quote, urlencode
from urllib.request import urlopen

import pandas as pd

from download_data import AIR_URL, CITIES, MIN_HOURS
from live_data import HISTORY_URL, HOURLY, daily_means, get_json

SENSOR_URL = "https://map-data.airgradient.com/map/api/v1/"
ARCHIVE_URL = "https://openaq-data-archive.s3.amazonaws.com/"
CONSULATE = "records/csv.gz/locationid=8664/"
MEASURED_FILE = "data/measured_daily.csv"
MIN_SENSORS = 3  # one broken sensor must not decide the value of a city
FIRST_SENSOR_DAY = "2025-05-24"


def get_sensors(path, **options):
    """Ask the AirGradient map API."""
    with urlopen(f"{SENSOR_URL}{path}?{urlencode(options)}", timeout=30) as response:
        return json.load(response)["data"]


def sensors_now(city):
    """One row for each sensor in the city: id, area, pm25. Readings older than 2 hours are left out."""
    latitude, longitude = CITIES[city]
    table = pd.DataFrame(get_sensors("measurements/current/area", measure="pm25", zoom=12,
                                     xmin=longitude - 0.17, xmax=longitude + 0.17,
                                     ymin=latitude - 0.15, ymax=latitude + 0.15))
    if table.empty:
        return pd.DataFrame(columns=["id", "area", "pm25"])
    table = table.rename(columns={"locationId": "id", "locationName": "area"})
    age = pd.Timestamp.now(tz="UTC") - pd.to_datetime(table["measuredAt"], utc=True)
    good = (table["dataSource"] == "AirGradient") & (table["pm25"] > 0) & (age < pd.Timedelta(hours=2))
    table = table.loc[good, ["id", "area", "pm25"]]
    # A value far below the rest of the city is a blocked or broken sensor, not clean air
    return table[table["pm25"] > table["pm25"].median() / 5].reset_index(drop=True)


def sensor_hours(ids, start, end):
    """Hourly PM2.5 of every sensor, in Pakistan time. start and end are Timestamps in Pakistan time."""
    def one_sensor(sensor):
        try:
            data = get_sensors(f"locations/{sensor}/measures/history", measure="pm25", bucketSize="1h",
                               start=(start - pd.Timedelta(hours=5)).isoformat() + "Z",
                               end=(end - pd.Timedelta(hours=5)).isoformat() + "Z")
        except OSError:  # one sensor that does not answer must not stop the others
            data = []
        return [(sensor, row["timebucket"], row["value"]) for row in data]

    with ThreadPoolExecutor(4) as pool:
        rows = [row for sensor_rows in pool.map(one_sensor, ids) for row in sensor_rows]
    hours = pd.DataFrame(rows, columns=["id", "time", "pm25"])
    hours["time"] = pd.to_datetime(hours["time"], utc=True).dt.tz_localize(None) + pd.Timedelta(hours=5)
    hours["pm25"] = hours["pm25"].astype(float)
    return hours[hours["pm25"] > 0]


def city_mean(hours, day):
    """Mean of each sensor, then the middle sensor of the city. day says which group each hour belongs to."""
    groups = hours.groupby(["id", day])["pm25"]
    means = groups.mean()[groups.count() >= MIN_HOURS]
    cities = means.groupby(level=1)
    return cities.median()[cities.count() >= MIN_SENSORS]


def daily_measured(ids, start, end):
    """Measured daily PM2.5 of the city, from the start day to the end day."""
    hours = sensor_hours(ids, pd.Timestamp(start), pd.Timestamp(end) + pd.Timedelta(days=1))
    hours = hours[hours["time"] < pd.Timestamp(end) + pd.Timedelta(days=1)]
    return city_mean(hours, hours["time"].dt.strftime("%Y-%m-%d").rename("date"))


def last_24_hours(ids):
    """Return (mean PM2.5 of the last 24 hours or None with too few sensors, all hourly values)."""
    now = pd.Timestamp.now(tz="Asia/Karachi").tz_localize(None)
    hours = sensor_hours(ids, now - pd.Timedelta(hours=24), now)
    mean = city_mean(hours, pd.Series("now", index=hours.index, name="date"))
    return None if mean.empty else float(mean.iloc[0]), hours


def load_measured():
    """The saved measured days, with the model values and weather of the same days."""
    return pd.read_csv(MEASURED_FILE)


def download_consulate():
    """Daily PM2.5 of the US Consulate in Lahore. The archive has one small file for each day."""
    files, token = [], ""
    while token is not None:
        with urlopen(f"{ARCHIVE_URL}?list-type=2&prefix={CONSULATE}{token}", timeout=60) as response:
            page = response.read().decode()
        files += re.findall("<Key>(.*?)</Key>", page)
        more = re.search("<NextContinuationToken>(.*?)</NextContinuationToken>", page)
        token = "&continuation-token=" + quote(more[1], safe="") if more else None

    def one_file(name):
        with urlopen(ARCHIVE_URL + name, timeout=60) as response:
            return pd.read_csv(io.BytesIO(gzip.decompress(response.read())))

    files = [name for name in files if name[-15:-7] >= "20220805"]
    with ThreadPoolExecutor(8) as pool:
        table = pd.concat(pool.map(one_file, files))
    table = table[(table["parameter"] == "pm25") & (table["value"] > 0)]  # -999 means no value
    # The time is the end of the hour, so one minute less gives the right day
    time = pd.to_datetime(table["datetime"], utc=True).dt.tz_convert("Asia/Karachi") - pd.Timedelta(minutes=1)
    hourly = table.groupby(time.dt.floor("h"))["value"].mean()
    days = hourly.groupby(hourly.index.strftime("%Y-%m-%d"))
    return days.mean()[days.count() >= MIN_HOURS]


def main():
    yesterday = (pd.Timestamp.now(tz="Asia/Karachi") - pd.Timedelta(days=1)).strftime("%Y-%m-%d")
    tables = []
    for city in CITIES:
        dates = {"start_date": "2022-08-05", "end_date": yesterday}
        table = daily_means(get_json(AIR_URL, city, {"hourly": "pm2_5", **dates}),
                            get_json(HISTORY_URL, city, {"hourly": HOURLY, "wind_speed_unit": "kmh", **dates}))
        table = table.rename(columns={"pm25": "model_pm25"}).rename_axis("date")
        table.insert(0, "measured", daily_measured(sensors_now(city)["id"], FIRST_SENSOR_DAY, yesterday))
        table.insert(0, "source", table["measured"].notna().map({True: "AirGradient", False: None}))
        if city == "Lahore":
            consulate = download_consulate().reindex(table.index)
            table.loc[consulate.notna(), "source"] = "US Consulate"
            table["measured"] = table["measured"].fillna(consulate)
        table.insert(0, "city", city)
        print(city, table["source"].value_counts().to_dict())
        tables.append(table.reset_index())
    pd.concat(tables).round(2).to_csv(MEASURED_FILE, index=False)


if __name__ == "__main__":
    main()
