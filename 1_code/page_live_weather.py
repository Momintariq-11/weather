"""page_live_weather.py - website page 1: weather and smog right now, and the smog forecast for the next days."""
import html
import os
from urllib.error import HTTPError

import pandas as pd
import streamlit as st

from download_dataset import ALERT_LIMIT
from week_forecast import ADVICE, WeekModel, air_level, predict_week
from live_weather_api import get_google, get_live, google_days, google_now, join_google, part_of_day
from sensor_pm25 import last_24_hours, load_measured, sensors_now

CITIES = ["Lahore", "Faisalabad"]

# How strong the cloud layer is, and its colour (red, green, blue from 0 to 1)
CLOUDS = {"clear": (0.15, "1 1 1"), "cloudy": (0.32, "1 1 1"), "fog": (0.36, "1 1 1"),
          "smog": (0.42, "0.85 0.7 0.48"), "rain": (0.28, "0.8 0.85 0.9"), "storm": (0.28, "0.7 0.75 0.85")}

get_live_cached = st.cache_data(ttl=600, show_spinner=False)(get_live)  # keep for 10 minutes
get_sensors_cached = st.cache_data(ttl=600, show_spinner=False)(sensors_now)
get_24_hours_cached = st.cache_data(ttl=3600, show_spinner=False)(last_24_hours)
# The free demo key allows 100 requests a day. Google's terms allow keeping these for 1 hour and 24 hours.
google_now_cached = st.cache_data(ttl=900, show_spinner=False)(lambda city, _key: google_now(
    get_google("currentConditions", city, _key, {})))
google_days_cached = st.cache_data(ttl=3 * 3600, show_spinner=False)(lambda city, _key: google_days(
    get_google("forecast/days", city, _key, {"days": 8, "pageSize": 8})))


@st.cache_resource(show_spinner=False)
def train_week_model():
    """The 7-day model, trained on all measured days."""
    model = WeekModel()
    model.train(load_measured())
    return model


def google_key():
    """The key from the server settings (Vercel) or .streamlit/secrets.toml, or None."""
    try:
        return os.environ.get("GOOGLE_WEATHER_KEY") or st.secrets.get("GOOGLE_WEATHER_KEY")
    except FileNotFoundError:  # no secrets file
        return None


def make_sky(kind, time):
    """HTML that fills the whole background: colour, clouds, stars or sun, rain and lightning."""
    strength, colour = CLOUDS[kind]
    if time == "night":
        strength = strength / 2
    red, green, blue = colour.split()
    layers = ""
    if kind == "clear" and time != "night":
        layers += '<div class="sun"></div>'
    if kind == "clear" and time == "night":
        layers += '<div class="moon"></div><svg>' + "".join(
            f'<circle class="star" cx="{i * 61.8 % 100:.1f}%" cy="{i * 37.3 % 100:.1f}%" r="{0.6 + i % 3 * 0.4:.1f}" '
            f'style="animation-delay:-{i % 7}s"/>' for i in range(130)) + "</svg>"
    # feTurbulence is the browser's own random noise. It gives a natural cloud texture without any picture.
    layers += (f'<svg class="clouds" style="opacity:{strength}"><filter id="cloud" x="0" y="0" width="1" height="1">'
               '<feTurbulence type="fractalNoise" baseFrequency="0.0022 0.006" numOctaves="5" seed="8"/>'
               f'<feColorMatrix values="0 0 0 0 {red}  0 0 0 0 {green}  0 0 0 0 {blue}  3.2 0 0 0 -1.25"/></filter>'
               '<rect width="100%" height="100%" filter="url(#cloud)"/></svg>')
    if kind in ("rain", "storm"):
        layers += "<svg>" + "".join(
            f'<line class="drop" x1="{i * 61.8 % 104:.1f}%" x2="{i * 61.8 % 104 - 0.4:.1f}%" y1="-6%" y2="-1%" '
            f'style="animation-delay:-{i * 0.137 % 1:.2f}s;animation-duration:{0.6 + i % 4 * 0.1:.1f}s"/>'
            for i in range(110)) + "</svg>"
    if kind == "storm":
        layers += ('<div class="flash"></div><svg class="bolt" viewBox="0 0 100 300">'
                   '<path d="M58 0L40 78L54 84L30 160L46 166L22 262L60 150L44 144L70 76L54 70L72 0z"/></svg>')
    return f'<div class="sky {kind} {time}" aria-hidden="true">{layers}</div>'


def wind_words(wind):
    """Short description of the wind. 6 km/h is the limit of Rule 2."""
    if wind < 6:
        return "Weak, smoke stays"
    return "Light" if wind < 15 else "Strong, clears smoke"


def humidity_words(humidity):
    """Short description of the humidity. 70 % is the limit in check_air()."""
    if humidity > 70:
        return "Damp"
    return "Comfortable" if humidity >= 40 else "Dry"


def visibility_words(km):
    if km < 1:
        return "Very poor"
    return "Poor" if km < 5 else "Good"


def clock_text(time):
    """12-hour time, such as 5:01 PM."""
    return f"{pd.Timestamp(time):%I:%M %p}".lstrip("0")


def draw_now(city, now, today, sensors, measured):
    """The weather now with sunrise and sunset, and the smog now."""
    if len(sensors):
        pm25 = sensors["pm25"].median()
        smog = "Smog today" if (measured or pm25) > ALERT_LIMIT else "No smog today"
        day = f", {count(measured)} over the last 24 hours" if measured is not None else ""
        air = (f"<b>{smog}.</b> {ADVICE[air_level(measured or pm25)]}"
               f"<small>PM2.5: {count(pm25)} now{day}. The limit is {ALERT_LIMIT}.</small>")
    else:
        air = "The smog sensors do not answer at the moment."
    facts = [("Feels like", f"{count(now['feels'])}°", "")] if "feels" in now else []
    facts += [("Humidity", f"{count(now['humidity'])} %", humidity_words(now["humidity"])),
              ("Wind", f"{count(now['wind'])} km/h", wind_words(now["wind"]))]
    if now["visibility"] is not None:
        facts.append(("Visibility", f"{now['visibility']:.1f} km", visibility_words(now["visibility"])))
    facts += [("Sunrise", clock_text(today["sunrise"]), ""), ("Sunset", clock_text(today["sunset"]), "")]
    boxes = "".join(f"<div>{name}<b>{value}</b><small>{words}</small></div>" for name, value, words in facts)
    st.markdown(f'<div class="now"><div class="place">{city}, {now["time"]:%A %d %B}, '
                f'{clock_text(now["time"])}<small>{now["source"]}</small></div>'
                f'<div class="temperature">{count(now["temperature"])}°</div>'
                f'<div class="words">{now["words"]}</div><div>{air}</div><div class="facts">{boxes}</div></div>',
                unsafe_allow_html=True)


def count(value):
    """A whole number that counts from the old value to the new one when the city or day changes (see style.css)."""
    return f'<span class="count" style="--number:{round(value)}"></span>'


def make_skeleton(*sizes):
    """Grey shapes that show where the data will be. Each size is (width, height, style) and fills one line."""
    return '<div class="skeleton">' + "".join(
        f'<div class="{style}" style="width:{width};height:{height}"></div>' for width, height, style in sizes) + "</div>"


def draw_rows(city, rows, daily, measured):
    """One line for each day. The plus opens the details."""
    styles = {"No smog": "", "Smog possible": "maybe", "Smog": "smoggy"}
    lines = ""
    for row in rows:
        weather, day, chance = daily.loc[row["day"]], pd.Timestamp(row["day"]), row["chance"] * 100
        lines += (f'<details><summary class="row {styles[row["answer"]]}">'
                  f'<div><b>{day:%A}</b><small>{day:%d %B}</small></div>'
                  f'<div>{weather["words"]}<small>{count(weather["temperature_2m_min"])}° to {count(weather["temperature_2m_max"])}°</small></div>'
                  f'<div>{count(chance)} % chance<div class="track"><div class="fill" style="width:{chance:.0f}%"></div></div></div>'
                  f'<div class="answer">{row["answer"]}</div><span class="plus"></span></summary>'
                  f'<div class="fold"><div><div class="boxes">'
                  f'<div>PM2.5<b>{count(row["pm25"])}</b><small>{air_level(row["pm25"])}</small></div>'
                  f'<div>Last 24 hours<b>{count(measured)}</b><small>Limit {ALERT_LIMIT}</small></div>'
                  f'<div>Wind<b>{count(row["wind_speed"])} km/h</b><small>{wind_words(row["wind_speed"])}</small></div>'
                  f'<div>Humidity<b>{count(row["humidity"])} %</b><small>{humidity_words(row["humidity"])}</small></div>'
                  f'<div>Rain<b>{count(weather["precipitation_probability_max"])} %</b><small>Chance</small></div>'
                  f'</div></div></div></details>')
    st.markdown(f'<div class="rows"><h3>Smog in {city}, next 7 days</h3>{lines}</div>',
                unsafe_allow_html=True)


def draw_areas(city, sensors, hours):
    """PM2.5 of every sensor, highest first. The plus opens its last 24 hours."""
    boxes = ""
    for row in sensors.sort_values("pm25", ascending=False).itertuples():
        own = hours[hours["id"] == row.id]
        if own.empty:
            more = "No record"
        else:
            top = own.loc[own["pm25"].idxmax()]
            more = (f"Last 24 hours<br>Average {own['pm25'].mean():.0f}<br>"
                    f"Peak {top['pm25']:.0f} at {clock_text(top['time'])}")
        boxes += (f'<details><summary><span>{html.escape(row.area)}</span><b>{count(row.pm25)}</b><small>{air_level(row.pm25)}</small>'
                  f'<span class="plus"></span></summary><div class="fold"><div><div class="boxes"><div>{more}</div></div></div></div></details>')
    st.markdown(f'<div class="rows"><h3>PM2.5 in {city} now</h3><div class="areas">{boxes}</div></div>',
                unsafe_allow_html=True)


def add_google(city, now, daily):
    """Use Google Weather if there is a key. Return (now, daily, note for the page)."""
    key = google_key()
    if not key:
        return now, daily, ""
    try:
        now = join_google(now, google_now_cached(city, key))
        days = google_days_cached(city, key)
        daily = daily.copy()
        daily.update(days)
        return now, daily, "Source: Includes weather data from Google. "
    except HTTPError as error:
        reason = "the 100 free requests of today are used" if error.code == 429 else f"error {error.code}, check the key"
        return now, daily, f"Google Weather did not answer ({reason}), so this is the airport and Open-Meteo. "
    except (OSError, ValueError, KeyError, TypeError) as error:
        return now, daily, f"Google Weather did not answer ({type(error).__name__}), so this is the airport and Open-Meteo. "


def load_city(city):
    """Everything the page needs for one city. All of it is cached, so the second time is quick."""
    now, daily, means = get_live_cached(city)
    now, daily, note = add_google(city, now, daily)
    try:
        sensors = get_sensors_cached(city)
        measured, hours = get_24_hours_cached(list(sensors["id"]))
    except (OSError, ValueError, KeyError):
        sensors, measured, hours = pd.DataFrame(columns=["id", "area", "pm25"]), None, None
    return now, daily, means, note, sensors, measured, hours


def remember(name, value):
    """Keep a choice in the page address. The online host cuts the connection every 5 minutes and then forgets it."""
    if st.query_params.get(name) != value:
        st.query_params[name] = value


def choose_city():
    """The Lahore / Faisalabad buttons."""
    if "city" not in st.session_state:
        saved = st.query_params.get("city")
        st.session_state["city"] = saved if saved in CITIES else CITIES[0]
    city = st.radio("City", CITIES, key="city", horizontal=True, label_visibility="collapsed")
    remember("city", city)
    return city


@st.fragment(run_every=300)  # look again every 5 minutes, so the page and its background follow the real weather
def show_live_page():
    sky = st.container()
    city = choose_city()
    clock = pd.Timestamp.now(tz="Asia/Karachi").tz_localize(None)
    loading = st.empty()
    if "live_loaded" not in st.session_state:  # only the first time. Later the old values stay until the new ones come
        sky = sky.empty()
        sky.markdown(make_sky("cloudy", "day" if 7 <= clock.hour < 17 else "night"), unsafe_allow_html=True)
        loading.markdown(make_skeleton(("19rem", "1.4rem", ""), ("12rem", "8rem", "soft"), ("24rem", "2rem", ""),
                                       ("30rem", "1.2rem", ""), ("100%", "4.6rem", "soft"), ("100%", "30rem", "card")),
                         unsafe_allow_html=True)
    try:
        now, daily, means, note, sensors, measured, hours = load_city(city)
    except (OSError, ValueError, KeyError) as error:  # no internet, or an unexpected answer
        loading.error(f"The live weather could not be loaded ({error}). Check the internet connection. "
                      "The Dataset page works without internet.")
        return
    week_model = train_week_model()
    loading.empty()
    st.session_state["live_loaded"] = True

    today = str(clock.date())
    kind, time = now["kind"], part_of_day(clock, daily.loc[today, "sunrise"], daily.loc[today, "sunset"])
    if len(sensors) and sensors["pm25"].median() > ALERT_LIMIT and kind not in ("rain", "storm", "fog"):
        kind = "smog"
    sky.markdown(make_sky(kind, time), unsafe_allow_html=True)
    draw_now(city, now, daily.loc[today], sensors, measured)
    week = predict_week(means, today, measured, week_model)
    if week:
        draw_rows(city, week, daily, measured)
    else:
        st.warning("Too few smog sensors answer at the moment, so there is no prediction.")
    if len(sensors):
        draw_areas(city, sensors, hours)
    st.caption(f"Smog = daily mean PM2.5 above {ALERT_LIMIT} µg/m³. The next days are estimates. {note}Other sources: "
               "aviationweather.gov, [Open-Meteo.com](https://open-meteo.com/) (CC BY 4.0), "
               "[AirGradient](https://www.airgradient.com/map/) (CC BY-SA 4.0).")
    try:  # load the other city now, so the switch does not have to wait
        load_city("Faisalabad" if city == "Lahore" else "Lahore")
    except (OSError, ValueError, KeyError):
        pass
