"""live_weather_api.py - gets the weather right now and the forecast from the internet.

With a Google key: Google Weather (see README).
Without a key:     "now" comes from the airport weather reports (METAR), the next days from Open-Meteo.com.
Sky, rain, smoke and fog always come from the airport, because the airport actually measures them.
"""
import json
import math
import time
from urllib.parse import urlencode
from urllib.request import Request, urlopen

import pandas as pd

from download_dataset import AIR_URL, CITIES, MIN_HOURS, MIN_PM25, NEW_NAMES

FORECAST_URL = "https://api.open-meteo.com/v1/forecast"
REPORT_URL = "https://aviationweather.gov/api/data/metar"
HISTORY_URL = "https://historical-forecast-api.open-meteo.com/v1/forecast"  # past days, made like the forecast
GOOGLE_URL = "https://weather.googleapis.com/v1/"
AIRPORTS = {"Lahore": "OPLA", "Faisalabad": "OPFA"}
MEASURED = "measured at the airport"
MIN_RAIN = 0.5  # mm
SMOKY_KM = 5     # smoke or haze that hides everything beyond this is shown as smog
HOURLY = "wind_speed_10m,relative_humidity_2m"
DAILY = ("weather_code,temperature_2m_max,temperature_2m_min,precipitation_sum,cloud_cover_mean,"
         "sunrise,sunset")


def get_json(url, city, options):
    """Ask the API about one city and return the answer as a dictionary."""
    latitude, longitude = CITIES[city]
    options = {"latitude": latitude, "longitude": longitude, "timezone": "Asia/Karachi", **options}
    with urlopen(url + "?" + urlencode(options), timeout=15) as response:
        return json.load(response)


def describe_cloud(percent):
    """Words for the cloud cover."""
    if percent <= 25:
        return "Clear", "clear"
    if percent <= 70:
        return "Partly cloudy", "cloudy"
    return "Cloudy", "cloudy"


def describe_forecast(code, rain_mm, cloud_cover):
    """Turn a forecast into (words, kind of sky). code is the WMO weather code.

    The forecast model often reports drizzle of 0.03 mm that nobody can feel, so rain below MIN_RAIN is ignored.
    """
    if code >= 95:
        return "Thunderstorm", "storm"
    if code >= 51 and rain_mm >= MIN_RAIN:
        return "Rain", "rain"
    if code in (45, 48):
        return "Fog", "fog"
    return describe_cloud(cloud_cover)


def describe_report(report):
    """Turn an airport report into (words, kind of sky). These are measured, not forecast."""
    weather = report.get("wxString") or ""  # codes such as FU = smoke, HZ = haze, FG = fog, RA = rain
    covers = {"FEW": ("Mostly clear", "clear"), "SCT": ("Partly cloudy", "cloudy"),
              "BKN": ("Mostly cloudy", "cloudy"), "OVC": ("Cloudy", "cloudy"), "OVX": ("Sky not visible", "fog")}
    words, kind = covers.get(report.get("cover"), ("Clear", "clear"))
    if "TS" in weather:
        return "Thunderstorm", "storm"
    if "DZ" in weather or "RA" in weather:
        return "Rain", "rain"
    if "FG" in weather:
        return "Fog", "fog"
    for code, name in (("FU", "smoke"), ("HZ", "haze"), ("BR", "mist"), ("DU", "dust"), ("SA", "dust")):
        if code in weather:
            if name in ("smoke", "haze") and visibility_km(report) < SMOKY_KM:
                kind = "smog"
            return f"{words}, {name} in the air", kind
    return words, kind


def visibility_km(report):
    """The report gives miles, and '6+' means six miles or more."""
    return float(str(report["visib"]).rstrip("+")) * 1.609


def get_report(city):
    """Newest measured weather from the city's airport, or None if there is no recent report."""
    with urlopen(f"{REPORT_URL}?ids={AIRPORTS[city]}&format=json", timeout=15) as response:
        reports = json.load(response)
    if not reports or time.time() - reports[0]["obsTime"] > 2 * 3600:
        return None
    return reports[0]


def measured_now(report):
    """Values for the page, changed to the units we use."""
    temp, dew_point = report["temp"], report["dewp"]
    # Magnus formula: relative humidity from temperature and dew point
    humidity = 100 * math.exp(17.625 * dew_point / (243.04 + dew_point) - 17.625 * temp / (243.04 + temp))
    words, kind = describe_report(report)
    return {"time": pd.Timestamp(report["obsTime"], unit="s") + pd.Timedelta(hours=5),  # Pakistan time
            "temperature": temp, "humidity": humidity, "wind": report["wspd"] * 1.852,  # knots to km/h
            "visibility": visibility_km(report), "words": words, "kind": kind, "source": MEASURED}


def forecast_now(current):
    """Used only when there is no airport report: the model's estimate for now."""
    words, kind = describe_forecast(current["weather_code"], current["precipitation"], current["cloud_cover"])
    return {"time": pd.Timestamp(current["time"]), "temperature": current["temperature_2m"],
            "humidity": current["relative_humidity_2m"], "wind": current["wind_speed_10m"],
            "visibility": None, "words": words, "kind": kind, "source": "model estimate, no airport report"}


def get_google(path, city, key, options):
    """Ask Google Weather about one city. The key travels in a header, so it never appears in an address."""
    latitude, longitude = CITIES[city]
    options = {"location.latitude": latitude, "location.longitude": longitude, **options}
    request = Request(f"{GOOGLE_URL}{path}:lookup?{urlencode(options)}", headers={"X-Goog-Api-Key": key})
    with urlopen(request, timeout=15) as response:
        return json.load(response)


def google_kind(name):
    """Kind of sky for Google's weather type, such as PARTLY_CLOUDY or LIGHT_RAIN."""
    if "THUNDER" in name:
        return "storm"
    if any(word in name for word in ("RAIN", "SHOWER", "HAIL", "SNOW")):
        return "rain"
    return "clear" if name in ("CLEAR", "MOSTLY_CLEAR") else "cloudy"


def google_now(answer):
    """Google's current conditions, changed to the names we use."""
    sky = answer["weatherCondition"]
    return {"time": pd.Timestamp(answer["currentTime"]).tz_convert("Asia/Karachi").tz_localize(None),
            "temperature": answer["temperature"]["degrees"], "feels": answer["feelsLikeTemperature"]["degrees"],
            "humidity": answer["relativeHumidity"], "wind": answer["wind"]["speed"]["value"],
            "visibility": answer["visibility"]["distance"], "words": sky["description"]["text"],
            "kind": google_kind(sky["type"]), "source": "Google Weather"}


def google_days(answer):
    """Google's daily forecast as a table with one row per day."""
    rows = {}
    for day in answer["forecastDays"]:
        date, light = day["displayDate"], day["daytimeForecast"]
        rows[f"{date['year']}-{date['month']:02}-{date['day']:02}"] = {
            "words": light["weatherCondition"]["description"]["text"],
            "temperature_2m_min": day["minTemperature"]["degrees"],
            "temperature_2m_max": day["maxTemperature"]["degrees"],
            "precipitation_probability_max": light["precipitation"]["probability"]["percent"]}
    return pd.DataFrame.from_dict(rows, orient="index")


def join_google(now, google):
    """Temperature, humidity and wind from Google. The sky, smoke and visibility stay as the airport measured them.

    Google's sky is an estimate: on 16 December 2026 it said light rain in Lahore while the airport reported no rain.
    """
    if now["source"] != MEASURED:
        return google
    return {**google, "visibility": now["visibility"], "words": now["words"], "kind": now["kind"],
            "source": "Google Weather, sky measured at the airport"}


def part_of_day(time, sunrise, sunset):
    """night, dawn, day or dusk. Dawn and dusk are the 40 minutes around sunrise and sunset."""
    near = pd.Timedelta(minutes=40)
    if abs(time - pd.Timestamp(sunrise)) <= near:
        return "dawn"
    if abs(time - pd.Timestamp(sunset)) <= near:
        return "dusk"
    return "day" if pd.Timestamp(sunrise) < time < pd.Timestamp(sunset) else "night"


def daily_table(weather):
    """The daily forecast with words for the sky."""
    daily = pd.DataFrame(weather["daily"]).set_index("time")
    daily["words"] = [describe_forecast(*values)[0] for values in
                      zip(daily["weather_code"], daily["precipitation_sum"], daily["cloud_cover_mean"])]
    return daily


def daily_means(air, weather):
    """Daily mean PM2.5, wind speed and humidity, made the same way as the training data.

    The PM2.5 forecast is shorter than the weather forecast, so the last days have no PM2.5 (NaN).
    """
    hourly = pd.DataFrame(weather["hourly"]).merge(pd.DataFrame(air["hourly"]), on="time", how="left")
    hourly = hourly.rename(columns=NEW_NAMES)
    numbers = hourly[["pm25", "wind_speed", "humidity"]].astype(float)
    numbers["pm25"] = numbers["pm25"].where(numbers["pm25"] >= MIN_PM25)  # source fault, see download_dataset.py
    groups = numbers.groupby(hourly["time"].str[:10])
    return groups.mean().where(groups.count() >= MIN_HOURS)


def get_live(city):
    """Return (values now, daily weather table, daily means) for today and the next 7 days."""
    weather = get_json(FORECAST_URL, city, {
        "current": "temperature_2m,relative_humidity_2m,weather_code,precipitation,cloud_cover,wind_speed_10m",
        "hourly": HOURLY, "daily": DAILY + ",precipitation_probability_max",
        "wind_speed_unit": "kmh", "forecast_days": 8})
    air = get_json(AIR_URL, city, {"hourly": "pm2_5", "forecast_days": 7})
    try:
        report = get_report(city)
        now = measured_now(report) if report else forecast_now(weather["current"])
    except (OSError, ValueError, KeyError, TypeError):  # airport service down, or an incomplete report
        now = forecast_now(weather["current"])
    return now, daily_table(weather), daily_means(air, weather)
