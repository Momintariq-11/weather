"""page_dataset.py - website page 2: browse the dataset day by day for either city.

Needs the files that run_pipeline.py makes. Click any bar, point or table row to open that day.
"""
import calendar
import html
import os

import altair as alt
import pandas as pd
import streamlit as st

from data_cleaning import FEATURES, clean
from download_dataset import ALERT_LIMIT
from page_live_weather import choose_city, count, humidity_words, make_skeleton, remember, wind_words
from file_loaders import CSVLoader
from run_pipeline import DATA_FILE, PLOTS
from sensor_pm25 import load_measured
from alert_models import (MISSED_DAY_COST, add_tomorrow, check_air, choose_model, compare_all, make_models,
                          predict_all, split_by_date)
from air_classes import AirReading
from make_plots import GOLD, ORANGE, TEAL, VIOLET

TABLE_FILE = "outputs/model_comparison.csv"
CLEAN_FILE = "outputs/cleaned_dataset.csv"
PICTURES = {"Correlation": "2_correlation_heatmap.png", "Distributions": "1_distributions.png"}
DAY_COLOURS = alt.Color("kind:N", title=None, scale=alt.Scale(domain=["Normal", "Alert"], range=[TEAL, ORANGE]),
                        legend=alt.Legend(orient="top"))


@st.cache_resource(show_spinner=False)  # train once, not every time a button is pressed
def train_model():
    """Train the same models as run_pipeline.py and return (selected model, test rows, predictions of every method)."""
    df, _ = clean(CSVLoader(DATA_FILE).load())
    train, test = split_by_date(add_tomorrow(df))
    models = make_models()
    model = choose_model(compare_all(train, test, models), models)
    return model, test, predict_all(train, test, models)


@st.cache_data(show_spinner=False)
def load_days():
    """Every day of the dataset with our prediction, what happened on the next day and the measured PM2.5."""
    days = pd.read_csv(CLEAN_FILE, parse_dates=["date"])
    model, test, _ = train_model()
    days["predicted"], days["risk"] = model.predict(days), model.predict_risk(days)
    days = days.merge(add_tomorrow(days)[["id", "tomorrow"]], on="id", how="left")
    days["is_test"] = days["date"] >= test["date"].min()
    measured = load_measured()
    measured["id"] = measured["city"] + "_" + measured["date"]
    days = days.merge(measured[["id", "measured"]], on="id", how="left")
    days["kind"] = days["label"].map({"A": "Alert", "N": "Normal"})
    return days.set_index("id", drop=False)


def draw_weather(title, reading, label, risk, happened="", note=""):
    """Weather panel for one reading. Real values control the moving background."""
    seconds = 60 / max(reading.wind_speed, 2)  # stronger wind = faster movement
    lines = "".join(f'<path class="wind" style="animation-delay:-{i * 1.7:.1f}s" '
                    f'd="M-50 {i * 24} C300 {i * 24 - 35} 700 {i * 24 + 35} 1150 {i * 24 - 10}"/>' for i in range(1, 13))
    # One particle for every 2 ug/m3 of PM2.5. The multiplications only spread them over the panel.
    particles = "".join(f'<circle class="particle" cx="{i * 379 % 1080}" cy="{i * 83 % 320}" r="{1.5 + i % 3}" '
                        f'style="animation-delay:-{i * 0.618 % 1 * seconds:.1f}s"/>' for i in range(int(reading.pm25 / 2)))
    today = check_air(reading.pm25, reading.wind_speed, reading.humidity)
    word, advice = ("Alert", "Smog is likely.") if label == "A" else ("Normal", "No smog day is expected.")
    smoggy = "smog" if reading.pm25 > ALERT_LIMIT else ""
    st.markdown(
        f'<div class="weather {smoggy}" style="--time:{seconds:.1f}s">'
        f'<svg aria-hidden="true">{lines}{particles}</svg><div class="text">'
        f'<div class="place">{html.escape(title)}<small>{note}</small></div>'
        f'<div><div class="big">{count(reading.pm25)}<small>µg/m³ PM2.5</small></div><div class="facts">'
        f'<div>Wind<b>{reading.wind_speed:.1f} km/h</b><small>{wind_words(reading.wind_speed)}</small></div>'
        f'<div>Humidity<b>{count(reading.humidity)} %</b><small>{humidity_words(reading.humidity)}</small></div>'
        f'<div>check_air()<b>{today.title()}</b><small>The CCP rule for this day</small></div></div></div>'
        f'<div class="next">Prediction for the next day<b>{word}</b>{advice}'
        f'<div class="track"><div class="fill" style="width:{risk * 100:.0f}%"></div></div>'
        f'Risk score {risk:.2f} out of 1<small>{happened}</small></div></div></div>', unsafe_allow_html=True)


def explain_day(day):
    """Small boxes with the steps from the readings to the answer."""
    points = [2 if day["pm25"] > 150 else 1 if day["pm25"] > 100 else 0, int(day["wind_speed"] < 6), int(day["humidity"] > 70)]
    side = "above" if day["label"] == "A" else "not above"
    known = pd.notna(day["measured"])
    steps = [("Label", day["kind"], f"PM2.5 {day['pm25']:.1f} is {side} {ALERT_LIMIT}"),
             ("check_air()", f"{sum(points)} points", f"{points[0]} PM2.5 + {points[1]} wind + {points[2]} humidity"),
             ("Model risk", f"{day['risk']:.2f}", "0.50 or more = Alert"),
             ("Real sensors", f"{day['measured']:.0f}" if known else "None",
              "Measured PM2.5 on this day" if known else "Not measured on this day")]
    return '<div class="boxes">' + "".join(
        f"<div>{name}<b>{value}</b><small>{words}</small></div>" for name, value, words in steps) + "</div>"


def draw_day(day):
    """Everything about one day of the dataset."""
    if pd.isna(day["tomorrow"]):
        happened = "The next day is not in the dataset."
    else:
        real = "Alert" if day["tomorrow"] == "A" else "Normal"
        verdict = "correct" if day["tomorrow"] == day["predicted"] else "missed smog" if real == "Alert" else "false alert"
        happened = f"The next day was really {real}: {verdict}."
    reading = AirReading(day["id"], day["pm25"], day["wind_speed"], day["humidity"], day["station"])
    draw_weather(f"{day['station']}, {day['date']:%A %d %B %Y}", reading, day["predicted"], day["risk"], happened,
                 "Test day, new for the model" if day["is_test"] else "Training day, the model learned from it")


@st.dialog("Day details", width="large")
def show_popup(day):
    draw_day(day)
    st.markdown(f'<div class="rows light">{explain_day(day)}</div>', unsafe_allow_html=True)


def open_clicked(key, ids=None):
    """Called by a click on a chart or table. Remembers the day, and the page then opens its details."""
    chosen = st.session_state[key]["selection"]
    if ids is None:
        picked = [point["id"] for point in chosen.get("pick", [])]
    else:
        picked = [ids[row] for row in chosen["rows"]]
    if picked:
        st.session_state["popup"] = picked[0]


def set_day(date):
    """Move the three dropdowns to this date."""
    st.session_state.update(year=date.year, month=date.month, day=date.day)


def move_day(step):
    """The arrow buttons: one day back or forward."""
    state = st.session_state
    set_day(pd.Timestamp(state["year"], state["month"], state["day"]) + pd.Timedelta(days=step))


def go_to_clicked_day(key, days):
    """A click in the month chart moves the dropdowns."""
    picked = st.session_state[key]["selection"].get("pick", [])
    if picked:
        set_day(days.loc[picked[0]["id"], "date"])


def clickable(chart):
    """Add a click that returns the id of the day. The chosen mark stays strong and the others become lighter."""
    pick = alt.selection_point(name="pick", fields=["id"])
    return chart.encode(opacity=alt.condition(pick, alt.value(1), alt.value(0.35))).add_params(pick)


def pm25_axis(top):
    """Vertical axis for PM2.5 where the grid line at the Alert limit is dashed and dark.

    Streamlit allows clicks only on charts with one layer, so the limit cannot be a second layer.
    """
    is_limit = f"datum.value == {ALERT_LIMIT}"
    return alt.Y("pm25:Q", title="PM2.5 (µg/m³), dashed = limit", scale=alt.Scale(domain=[0, max(top, 160) * 1.03]), axis=alt.Axis(
        values=list(range(0, int(top) + 50, 50)) if top > ALERT_LIMIT else [0, 50, 100, 150],
        gridDash=alt.condition(is_limit, alt.value([6, 4]), alt.value([])),
        gridColor=alt.condition(is_limit, alt.value("#444444"), alt.value("#e3e8ec"))))


def choose_day(data):
    """City buttons and Day, Month and Year dropdowns. Returns (days of the city, the chosen day)."""
    places = st.columns([3, 0.45, 1, 1.4, 1, 0.45], vertical_alignment="bottom")
    with places[0]:
        city = choose_city()
    days = data[data["station"] == city]
    dates, state = days["date"], st.session_state
    if "year" not in state:
        saved = dates[dates.dt.strftime("%Y-%m-%d") == st.query_params.get("day")]  # empty if there is no such day
        set_day(saved.max() if len(saved) else dates.max())
    year = places[4].selectbox("Year", sorted(dates.dt.year.unique()), key="year")
    months = sorted(dates[dates.dt.year == year].dt.month.unique())
    # Streamlit forgets the choice when the list changes, so it is always set again. 2022 starts in August.
    state["month"] = min(months, key=lambda number: abs(number - state["month"]))
    month = places[3].selectbox("Month", months, key="month", format_func=lambda number: calendar.month_name[number])
    in_month = days[(dates.dt.year == year) & (dates.dt.month == month)]
    numbers = list(in_month["date"].dt.day)
    state["day"] = min(numbers, key=lambda number: abs(number - state["day"]))  # 31 April becomes 30 April
    number = places[2].selectbox("Day", numbers, key="day")
    day = in_month[in_month["date"].dt.day == number].iloc[0]
    remember("day", str(day["date"].date()))
    places[1].button("", icon=":material/chevron_left:", help="Day before", on_click=move_day, args=(-1,), key="back",
                     disabled=day["date"] == dates.min())
    places[5].button("", icon=":material/chevron_right:", help="Next day", on_click=move_day, args=(1,), key="forward",
                     disabled=day["date"] == dates.max())
    return days, in_month, day


def draw_month(days, in_month, day):
    """One bar for each day of the chosen month. A click chooses that day."""
    worst, sensors = in_month.loc[in_month["pm25"].idxmax()], in_month["measured"].mean()
    boxes = [("Alert days", f"{count((in_month['label'] == 'A').sum())} of {len(in_month)}", f"PM2.5 above {ALERT_LIMIT}"),
             ("Average", count(in_month["pm25"].mean()), "PM2.5 in the dataset"),
             ("Worst day", count(worst["pm25"]), f"{worst['date']:%A %d %B}"),
             ("Real sensors", "None" if pd.isna(sensors) else count(sensors), "Average measured PM2.5")]
    st.markdown(f'<div class="rows light"><h3>{day["station"]} in {day["date"]:%B %Y}</h3><div class="boxes">' + "".join(
        f"<div>{name}<b>{value}</b><small>{words}</small></div>" for name, value, words in boxes) + "</div></div>",
        unsafe_allow_html=True)
    st.caption("Click a bar to choose that day.")
    key = f"month_{day['station']}_{day['date']:%Y_%m}"
    table = in_month.assign(number=in_month["date"].dt.day, chosen=in_month["id"] == day["id"])
    pick = alt.selection_point(name="pick", fields=["id"])
    bars = alt.Chart(table).mark_bar(cornerRadiusEnd=6, cursor="pointer").encode(
        x=alt.X("number:O", title=None, axis=alt.Axis(labelAngle=0)), y=pm25_axis(table["pm25"].max()),
        color=DAY_COLOURS, opacity=alt.condition("datum.chosen", alt.value(1), alt.value(0.45)),
        tooltip=[alt.Tooltip("date:T", title="Day", format="%A %d %B %Y"), alt.Tooltip("pm25:Q", title="PM2.5", format=".0f"),
                 alt.Tooltip("wind_speed:Q", title="Wind (km/h)", format=".1f"),
                 alt.Tooltip("humidity:Q", title="Humidity (%)", format=".0f")]).add_params(pick)
    st.altair_chart(bars.properties(height=260, background="transparent"), key=key, on_select=lambda: go_to_clicked_day(key, days))


def show_prediction():
    st.subheader("Enter today's readings")
    with st.form("readings"):
        columns = st.columns(3)
        pm25 = columns[0].number_input("PM2.5 (µg/m³)", value=160.0)
        wind = columns[1].number_input("Wind speed (km/h)", value=4.0)
        humidity = columns[2].number_input("Humidity (%)", value=75.0)
        pressed = st.form_submit_button("Predict tomorrow", type="primary")
    if pressed:
        try:
            reading = AirReading("web", pm25, wind, humidity)  # the setters check the ranges
        except ValueError as error:
            st.error(f"Invalid reading: {error}")
            return
        row = pd.DataFrame([[pm25, wind, humidity]], columns=FEATURES)
        model = train_model()[0]
        draw_weather("Your reading", reading, model.predict(row)[0], model.predict_risk(row)[0])


def click_table(table, ids, key, **options):
    """A table where a click on a row opens that day."""
    ids = list(ids)
    st.dataframe(table, hide_index=True, key=key, selection_mode="single-row", on_select=lambda: open_clicked(key, ids),
                 **options)


def show_comparison():
    model, test, predictions = train_model()
    table = pd.read_csv(TABLE_FILE)
    smog = (test["tomorrow"] == "A").to_numpy()
    st.subheader(f"Who catches the {smog.sum()} smog days?")
    st.caption("Each dot is one smog day in the test period. Filled = warned in time. Empty = missed. "
               "Point at a dot to see its day.")
    for row in table.to_dict("records"):
        dots = ""
        for number, (day, answer) in enumerate(zip(test[smog].to_dict("records"), pd.Series(predictions[row["method"]])[smog])):
            next_day = day["date"] + pd.Timedelta(days=1)
            dots += (f'<span class="{"dot caught" if answer == "A" else "dot"}" style="animation-delay:{number * 25}ms" '
                     f'title="{day["station"]}, {next_day:%d %B %Y}: {"caught" if answer == "A" else "missed"}"></span>')
        selected = row["method"] == model.name
        st.markdown(f'<div class="method {"selected" if selected else ""}">'
                    f'<div><b>{html.escape(row["method"])}</b>{"<small>Selected model</small>" if selected else ""}</div>'
                    f'<div class="dots">{dots}</div>'
                    f'<div><b>{smog.sum() - row["missed_smog_days"]} of {smog.sum()} caught</b>'
                    f'<small>{row["false_alerts"]} false alerts</small></div></div>', unsafe_allow_html=True)

    st.subheader("Which days did a method get wrong?")
    st.caption("Click a method, then click one of its days.")
    table["accuracy"] = (table["accuracy"] * 100).round(2)
    names = list(table["method"])
    table.columns = ["Method", "Accuracy (%)", "Missed smog days", "False alerts", "Cost"]
    chosen = st.dataframe(table, hide_index=True, key="methods", on_select="rerun", selection_mode="single-row")
    st.caption(f"Cost = {MISSED_DAY_COST} x missed smog days + false alerts. Lower is better.")
    name = names[chosen["selection"]["rows"][0]] if chosen["selection"]["rows"] else model.name
    wrong = test.assign(predicted=predictions[name])
    wrong = wrong[wrong["predicted"] != wrong["tomorrow"]].sort_values("date")
    st.markdown(f"**{name}: {len(wrong)} wrong days**")
    click_table(pd.DataFrame({"Mistake": wrong["tomorrow"].map({"A": "Missed smog", "N": "False alert"}),
                              "City": wrong["station"], "Day of the reading": wrong["date"].dt.strftime("%d %b %Y"),
                              "PM2.5": wrong["pm25"], "Wind (km/h)": wrong["wind_speed"], "Humidity (%)": wrong["humidity"]}),
                wrong["id"], f"wrong_{name}")


def show_plots(data, city):
    names = ["Every day", "Alert days per month", "PM2.5 and wind", "Both cities", *PICTURES]
    name = st.radio("Choose a plot", names, horizontal=True)
    if name in PICTURES:
        st.image(os.path.join(PLOTS, PICTURES[name]), width="stretch")
        st.caption("This plot summarises all days together, so it has no single day to open.")
        return
    days = data if name == "Both cities" else data[data["station"] == city]
    day_tip = [alt.Tooltip("station:N", title="City"), alt.Tooltip("date:T", title="Day", format="%A %d %B %Y"),
               alt.Tooltip("pm25:Q", title="PM2.5", format=".0f"), alt.Tooltip("wind_speed:Q", title="Wind", format=".1f")]
    pm25 = pm25_axis(days["pm25"].max())
    # One row per city and month. Its id is the day with the highest PM2.5, so a click opens that day.
    groups = days.groupby(["station", days["date"].dt.strftime("%Y-%m").rename("month")])
    months = groups.agg(alerts=("label", lambda label: (label == "A").sum()), mean=("pm25", "mean"), id=("pm25", "idxmax"))
    months = months.reset_index()
    month = alt.X("yearmonth(month):T", title=None)
    month_tip = [alt.Tooltip("station:N", title="City"), alt.Tooltip("yearmonth(month):T", title="Month", format="%B %Y"),
                 alt.Tooltip("alerts:Q", title="Alert days"), alt.Tooltip("mean:Q", title="Mean PM2.5", format=".0f")]
    if name == "Every day":
        hint = f"Each point is one day in {city}. Click a point to open the day."
        points = alt.Chart(days).mark_circle(size=45, cursor="pointer")
        chart = clickable(points.encode(x=alt.X("date:T", title=None), y=pm25, color=DAY_COLOURS, tooltip=day_tip))
    elif name == "PM2.5 and wind":
        hint = f"Weak wind goes with high PM2.5 in {city}. Click a point to open the day."
        points = alt.Chart(days).mark_circle(size=45, cursor="pointer")
        chart = clickable(points.encode(x=alt.X("wind_speed:Q", title="Wind speed (km/h)"), y=pm25, color=DAY_COLOURS,
                                        tooltip=day_tip))
    elif name == "Alert days per month":
        hint = f"Click a month to open its worst day in {city}."
        bars = alt.Chart(months).mark_bar(cornerRadiusEnd=6, color=ORANGE, cursor="pointer", size=11)
        chart = clickable(bars.encode(x=month, y=alt.Y("alerts:Q", title="Alert days"), tooltip=month_tip))
    else:
        hint = "Mean PM2.5 of each month. Click a point to open the worst day of that month."
        marks = alt.Chart(months).mark_line(strokeWidth=2, cursor="pointer", point=alt.OverlayMarkDef(size=70, cursor="pointer"))
        chart = marks.encode(x=month, y=alt.Y("mean:Q", title="Mean PM2.5 (µg/m³)"), tooltip=month_tip, color=alt.Color(
            "station:N", title=None, scale=alt.Scale(domain=["Faisalabad", "Lahore"], range=[VIOLET, GOLD]),
            legend=alt.Legend(orient="top"))).add_params(alt.selection_point(name="pick", fields=["id"]))
    st.caption(hint)
    key = f"plot_{name}_{city}"
    st.altair_chart(chart.properties(height=380, background="transparent"), key=key, on_select=lambda: open_clicked(key))


def show_report(data, city):
    st.subheader(f"Test days in {city}, highest risk first")
    st.caption("Click a row to open the day. Predicted and Really are for the next day.")
    report = data[(data["station"] == city) & data["is_test"] & data["tomorrow"].notna()].sort_values("risk", ascending=False)
    words = {"A": "Alert", "N": "Normal"}
    click_table(pd.DataFrame({"Date": report["date"].dt.strftime("%d %b %Y"), "Risk": report["risk"],
                              "Predicted": report["predicted"].map(words), "Really": report["tomorrow"].map(words),
                              "PM2.5": report["pm25"], "Wind (km/h)": report["wind_speed"],
                              "Humidity (%)": report["humidity"]}), report["id"], f"report_{city}",
                column_config={"Risk": st.column_config.ProgressColumn(min_value=0, max_value=1, format="%.2f")})


def show_dataset_page():
    if not all(os.path.exists(path) for path in (TABLE_FILE, CLEAN_FILE)):
        st.warning("No results yet. Run run_pipeline.py first.")
        return
    loading = st.empty()
    if "dataset_loaded" not in st.session_state:  # only the first time, while the models train
        loading.markdown(make_skeleton(("100%", "2.6rem", ""), ("100%", "19rem", "card"), ("100%", "3.2rem", "soft"),
                                       ("100%", "24rem", "card")), unsafe_allow_html=True)
    data = load_days()
    loading.empty()
    st.session_state["dataset_loaded"] = True
    with st.container(key="picker"):
        days, in_month, day = choose_day(data)
    draw_day(day)
    st.markdown('<div class="rows light"><details><summary class="line">How this day was calculated<span class="plus"></span>'
                f'</summary><div class="fold"><div>{explain_day(day)}</div></div></details></div>', unsafe_allow_html=True)
    with st.container(key="month_card"):
        draw_month(days, in_month, day)
    with st.container(key="more_card"):
        plots_tab, report_tab, compare_tab, try_tab = st.tabs(["Plots", "Risk report", "Compare models", "Try a reading"])
        with plots_tab:
            show_plots(data, day["station"])
        with report_tab:
            show_report(data, day["station"])
        with compare_tab:
            show_comparison()
        with try_tab:
            show_prediction()
    st.caption("The dataset has modelled values from [Open-Meteo.com](https://open-meteo.com/) (CC BY 4.0) and CAMS. Real sensors: "
               "US Consulate Lahore through OpenAQ, and [AirGradient](https://www.airgradient.com/map/) (CC BY-SA 4.0).")
    if "popup" in st.session_state:
        show_popup(data.loc[st.session_state.pop("popup")])
