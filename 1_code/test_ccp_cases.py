"""test_ccp_cases.py - our tests. Checks the code against the hand calculations in the CCP report
and the boundary cases (empty file, -999, duplicate IDs, values right on the limit, ...).

Run:  python test_ccp_cases.py
"""
import os
import tempfile
from collections import Counter

from data_cleaning import alert_percentage, clean, group_average
from week_forecast import ADVICE, LEVELS, WeekModel, air_level, make_pairs, predict_week, smog_answer
from live_weather_api import (MEASURED, daily_means, describe_forecast, describe_report, google_days, google_kind, google_now, join_google,
                       measured_now, part_of_day)
from file_loaders import CSVLoader, DataLoader, JSONLoader
from alert_models import add_tomorrow, check_air, choose_model, evaluate, make_models, rule_1, rule_2, run_check_air, split_by_date
from sensor_pm25 import city_mean
from air_classes import AirReading, AlertRecord, Station

import pandas as pd
from streamlit.testing.v1 import AppTest

FOLDER = os.path.dirname(os.path.abspath(__file__))
HEADER = "id,pm25,wind_speed,humidity,label\n"


def sample():
    return clean(CSVLoader(os.path.join(FOLDER, "data", "ccp_sample.csv")).load())


def load_text(loader, text):
    """Write text to a temporary file, then load it with the given loader class."""
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "test_file")
        with open(path, "w", encoding="utf-8") as file:
            file.write(text)
        return loader(path).load()


def is_rejected(action):
    """True if the action raises ValueError."""
    try:
        action()
    except ValueError:
        return True
    return False


# ---------- CCP tasks 1 to 6 ----------

def test_task1_cleaned_dataset():
    df, _ = sample()
    assert list(df["id"]) == ["D01", "D02", "D03", "D04", "D05", "D06", "D07", "D08", "D09", "D10"]


def test_csv_and_json_give_the_same_result():
    from_json, _ = clean(JSONLoader(os.path.join(FOLDER, "data", "ccp_sample.json")).load())
    assert from_json.equals(sample()[0])


def test_task2_medians():
    df, medians = sample()
    assert medians["pm25"] == 118 and medians["wind_speed"] == 5
    filled = df.set_index("id")
    assert filled.loc["D03", "pm25"] == 118 and filled.loc["D10", "wind_speed"] == 5


def test_task3_groups_and_correlation():
    df, _ = sample()
    groups = group_average(df, "label").round(1)
    assert list(groups.loc["A"]) == [231.8, 3.0, 74.2]
    assert list(groups.loc["N"]) == [84.0, 9.6, 56.2]
    assert alert_percentage(df) == 50
    corr = df[["pm25", "wind_speed", "humidity"]].corr().round(2)
    assert corr.loc["pm25", "wind_speed"] == -0.33
    assert corr.loc["pm25", "humidity"] == 0.78
    assert corr.loc["wind_speed", "humidity"] == -0.12


def test_task4_check_air():
    assert check_air(175, 7, 56) == "ADVISORY"
    assert check_air(125, 5, 84) == "ALERT"
    assert check_air(-999, 5, 56) == "INVALID"
    results = run_check_air(sample()[0])
    assert results == ["ALERT", "ALERT", "ADVISORY", "NORMAL", "ALERT",
                       "ADVISORY", "ALERT", "NORMAL", "NORMAL", "NORMAL"]
    assert Counter(results) == {"ALERT": 4, "ADVISORY": 2, "NORMAL": 4}


def test_task5_rules():
    df, _ = sample()
    for rule, accuracy, wrong_ids in [(rule_1, 0.9, ["D03"]), (rule_2, 0.7, ["D02", "D06", "D10"])]:
        predicted = rule(df)
        assert evaluate(df["label"], predicted)["accuracy"] == accuracy
        assert list(df["id"][df["label"] != predicted]) == wrong_ids


def test_task6_models():
    actual = "AAAAANNNNN"
    logistic = evaluate(actual, "AAAAAAANNN")
    tree = evaluate(actual, "AAAANNNNNN")
    assert logistic == {"accuracy": 0.8, "missed_smog_days": 0, "false_alerts": 2, "cost": 2}
    assert tree == {"accuracy": 0.9, "missed_smog_days": 1, "false_alerts": 0, "cost": 3}
    table = pd.DataFrame([{"method": "Logistic regression", **logistic},
                          {"method": "Decision tree", **tree}])
    assert choose_model(table, make_models()).name == "Logistic regression"


# ---------- Boundary and failure cases ----------

def test_missing_value_is_kept_as_missing():
    assert AirReading("X", "--", 5, 50).pm25 is None


def test_range_limits():
    AirReading("X", 0, 0, 0)          # lowest valid values
    AirReading("X", 1000, 150, 100)   # highest valid values
    for values in [(-999, 5, 50), (1000.1, 5, 50), (50, -1, 50), (50, 150.1, 50),
                   (50, 5, -1), (50, 5, 100.1), ("abc", 5, 50), ("nan", 5, 50)]:
        assert is_rejected(lambda: AirReading("X", *values))


def test_setters_protect_the_object():
    reading = AirReading("X", 50, 5, 50)
    assert is_rejected(lambda: setattr(reading, "pm25", -999))
    assert reading.pm25 == 50  # the old value is still there
    assert is_rejected(lambda: AlertRecord(reading, "Maybe"))
    assert is_rejected(lambda: AlertRecord(reading, "A", 1.5))


def test_station_average_risk():
    station = Station("S1")
    for risk in (0.2, 0.6):
        station.add_record(AlertRecord(AirReading("X", 50, 5, 50, "S1"), "N", risk))
    assert round(station.average_risk(), 6) == 0.4
    assert is_rejected(lambda: station.add_record(AlertRecord(AirReading("X", 50, 5, 50, "S2"))))


def test_duplicate_id_keeps_the_valid_copy():
    rows = load_text(CSVLoader, HEADER + "X1,-999,5,50,N\nX1,80,5,50,N\nX1,90,5,50,N\n")
    df, _ = clean(rows)
    assert list(df["pm25"]) == [80]


def test_missing_and_empty_files():
    assert CSVLoader("no_such_file.csv").load() == []
    assert JSONLoader("no_such_file.json").load() == []
    assert load_text(CSVLoader, "") == []
    assert load_text(JSONLoader, "") == []
    assert clean([])[0].empty


def test_malformed_rows_are_skipped():
    rows = load_text(CSVLoader, HEADER + "X1,80,5,50,N\nX2,80\nX3,80,5,50,N,extra\n")
    assert [row["id"] for row in rows] == ["X1"]


def test_malformed_json():
    assert load_text(JSONLoader, '[{"id": "X1", "pm25": 80,') == []
    rows = load_text(JSONLoader, '[{"id": "X1", "pm25": 80, "wind_speed": 5, "humidity": 50},'
                                 ' {"id": "X2"}, "text"]')
    assert [row["id"] for row in rows] == ["X1"]


def test_values_exactly_on_a_threshold():
    assert check_air(150, 6, 70) == "NORMAL"    # 150 is not > 150, 6 is not < 6, 70 is not > 70
    assert check_air(151, 6, 70) == "ADVISORY"
    assert check_air(100, 6, 70) == "NORMAL"
    assert check_air(0, 6, 70) == "NORMAL" and check_air(1000, 6, 70) == "ADVISORY"
    assert check_air(1001, 6, 70) == "INVALID"
    assert rule_1(pd.DataFrame({"pm25": [150, 151]})) == ["N", "A"]
    assert rule_2(pd.DataFrame({"wind_speed": [6, 5.9]})) == ["N", "A"]


def test_tomorrow_label_uses_the_same_city_and_the_next_day():
    df = pd.DataFrame({"station": ["L", "L", "L", "F", "F"],
                       "date": pd.to_datetime(["2026-01-01", "2026-01-02", "2026-01-04",
                                               "2026-01-01", "2026-01-02"]),
                       "label": ["N", "A", "N", "N", "N"]})
    pairs = add_tomorrow(df).set_index("station")
    # L 2 Jan is dropped because 3 Jan is missing, and the last day of each city has no tomorrow
    assert dict(pairs["tomorrow"]) == {"L": "A", "F": "N"}


def test_split_trains_on_old_days_only():
    df = pd.DataFrame({"date": pd.date_range("2026-01-01", periods=10)})
    train, test = split_by_date(df)
    assert len(train) == 8 and len(test) == 2 and train["date"].max() < test["date"].min()


def test_forecast_words():
    assert describe_forecast(51, 0.03, 10) == ("Clear", "clear")  # drizzle too small to feel
    assert describe_forecast(61, 4, 90) == ("Rain", "rain")
    assert describe_forecast(45, 0, 10) == ("Fog", "fog")
    assert describe_forecast(95, 0, 90) == ("Thunderstorm", "storm")
    assert describe_forecast(3, 0, 60) == ("Partly cloudy", "cloudy")


def test_smog_answer_limits():
    assert [smog_answer(x) for x in (0.24, 0.25, 0.49, 0.5)] == ["No smog", "Smog possible", "Smog possible", "Smog"]


def test_air_levels():
    assert [air_level(x) for x in (9, 35.4, 55.4, 125.4, 225.4, 226)] == [
        "Good", "Moderate", "Unhealthy for sensitive groups", "Unhealthy", "Very unhealthy", "Hazardous"]


def test_week_model_learns_from_measured_days():
    table = pd.read_csv(os.path.join(FOLDER, "data", "measured_daily.csv"))
    model = WeekModel()
    model.train(table[table["date"] < "2026-08-25"])
    test = make_pairs(table[(table["source"] == "AirGradient") & (table["date"] >= "2026-08-25")], 1)
    amounts, chances = model.predict(test, 1)
    real = test["answer"]
    old = 2.718281828 ** test["model_then"]
    assert abs(amounts - real).mean() < abs(old - real).mean() * 0.7  # much closer than the modelled PM2.5
    assert ((real > 150) & (chances < 0.25)).sum() < ((real > 150) & (old <= 150)).sum() / 3  # far fewer missed days

    means = pd.DataFrame({"pm25": [100, 90, None, None], "wind_speed": [3, 3, 3, 15], "humidity": [80, 80, 80, 40]},
                         index=["2026-12-01", "2026-12-02", "2026-12-03", "2026-12-04"])
    week = predict_week(means, "2026-12-01", 200, model)
    assert [day["day"] for day in week] == list(means.index[1:])  # continues after the PM2.5 forecast ends
    assert week[2]["pm25"] < week[1]["pm25"]  # strong wind cleans the air
    assert predict_week(means, "2026-12-01", None, model) == []
    assert set(ADVICE) == {name for _, name in LEVELS} | {"Hazardous"}


def test_pairs_do_not_jump_over_missing_days():
    table = pd.DataFrame({"city": "Lahore", "date": ["2026-01-01", "2026-01-03"], "measured": [100, 200],
                          "model_pm25": [50, 60], "wind_speed": [5, 5], "humidity": [60, 60]})
    assert len(make_pairs(table, 1)) == 0 and list(make_pairs(table, 2)["answer"]) == [200]


def test_city_mean_ignores_one_broken_sensor():
    hours = pd.DataFrame([(sensor, value) for sensor, value in ((1, 6), (2, 100), (3, 120)) for _ in range(18)],
                         columns=["id", "pm25"])
    day = pd.Series("2026-12-16", index=hours.index, name="date")
    assert city_mean(hours, day)["2026-12-16"] == 100
    assert city_mean(hours[hours["id"] > 1], day[hours["id"] > 1]).empty  # two sensors are too few


def test_part_of_day():
    times = {"05:00": "night", "06:40": "dawn", "12:00": "day", "16:30": "dusk", "17:30": "dusk", "18:00": "night"}
    for time, answer in times.items():
        assert part_of_day(pd.Timestamp(f"2026-12-16 {time}"), "2026-12-16T06:54", "2026-12-16T17:01") == answer


def test_google_answers():
    # Shape of the answers from the Google Weather API documentation, with our own numbers
    sky = {"description": {"text": "Partly sunny"}, "type": "PARTLY_CLOUDY"}
    google = google_now({"currentTime": "2026-12-16T10:00:00.5Z", "weatherCondition": sky, "relativeHumidity": 60,
                         "temperature": {"degrees": 17.2}, "feelsLikeTemperature": {"degrees": 16.9},
                         "wind": {"speed": {"value": 5}}, "visibility": {"distance": 3}})
    assert google["temperature"] == 17.2 and google["kind"] == "cloudy" and google["time"].hour == 15
    airport = {"source": MEASURED, "temperature": 20, "visibility": 2.5, "words": "Clear, smoke in the air", "kind": "smog"}
    both = join_google(airport, {**google, "kind": "rain", "words": "Light rain"})
    assert both["temperature"] == 17.2 and both["kind"] == "smog" and both["visibility"] == 2.5  # no rain at the airport
    assert join_google({**airport, "source": "model estimate"}, google) == google
    assert [google_kind(x) for x in ("CLEAR", "SCATTERED_THUNDERSTORMS", "RAIN_SHOWERS")] == ["clear", "storm", "rain"]
    days = google_days({"forecastDays": [{
        "displayDate": {"year": 2026, "month": 12, "day": 7}, "minTemperature": {"degrees": 8},
        "maxTemperature": {"degrees": 21}, "daytimeForecast": {
            "weatherCondition": sky, "precipitation": {"probability": {"percent": 5}}}}]})
    assert days.loc["2026-12-07", "words"] == "Partly sunny" and days.loc["2026-12-07", "temperature_2m_max"] == 21


def test_airport_report_words():
    # The real Lahore report of 16 December 2026, 14:30
    report = {"obsTime": 1797413400, "temp": 20, "dewp": 10, "wspd": 2, "visib": 1.55, "wxString": "FU", "cover": "SCT"}
    now = measured_now(report)
    assert now["words"] == "Partly cloudy, smoke in the air" and now["kind"] == "smog"  # only 2.5 km visible
    assert str(now["time"]) == "2026-12-16 14:30:00" and now["temperature"] == 20
    assert round(now["visibility"], 1) == 2.5 and round(now["humidity"]) == 53
    assert describe_report({**report, "visib": 4})[1] == "cloudy"  # a little smoke does not hide the sky
    assert describe_report({**report, "wxString": "-RA BR"}) == ("Rain", "rain")
    assert describe_report({**report, "wxString": None, "cover": "CLR", "visib": "6+"}) == ("Clear", "clear")


def test_live_daily_means_need_18_hours():
    hours = [f"2026-01-01T{h:02}:00" for h in range(24)] + [f"2026-01-02T{h:02}:00" for h in range(24)]
    pm25 = [100] * 24 + [50] * 17 + [None] * 7  # the second day has only 17 values
    means = daily_means({"hourly": {"time": hours, "pm2_5": pm25}},
                        {"hourly": {"time": hours, "wind_speed_10m": [5] * 48, "relative_humidity_2m": [60] * 48}})
    assert means["pm25"].isna().tolist() == [False, True]
    assert list(means.loc["2026-01-01", ["pm25", "wind_speed", "humidity"]]) == [100, 5, 60]


def test_dataset_page_dropdowns():
    def page():
        from page_dataset import show_dataset_page
        show_dataset_page()

    app = AppTest.from_function(page, default_timeout=120).run()
    app.selectbox(key="year").set_value(2024).run()
    assert (app.selectbox(key="day").value, app.selectbox(key="month").value) == (30, 11)  # only the year changes
    app.selectbox(key="month").set_value(1).run()
    app.selectbox(key="day").set_value(31).run()
    app.selectbox(key="month").set_value(4).run()  # 31 April does not exist
    assert not app.exception and app.selectbox(key="day").value == 30
    assert any("Lahore, Tuesday 30 April 2024" in text.value for text in app.markdown)


def test_choice_survives_a_new_server():
    """After a cut connection only the page address is left. It must bring back the city and the day."""
    def page():
        from page_dataset import show_dataset_page
        show_dataset_page()

    app = AppTest.from_function(page, default_timeout=120)
    app.query_params["city"], app.query_params["day"] = "Faisalabad", "2024-04-30"
    app.run()
    assert (app.radio(key="city").value, app.selectbox(key="day").value) == ("Faisalabad", 30)
    assert any("Faisalabad, Tuesday 30 April 2024" in text.value for text in app.markdown)

    wrong = AppTest.from_function(page, default_timeout=120)
    wrong.query_params["city"], wrong.query_params["day"] = "Karachi", "hello"
    wrong.run()
    assert not wrong.exception and wrong.radio(key="city").value == "Lahore"


def test_base_loader_cannot_load():
    try:
        DataLoader("x").load()
    except NotImplementedError:
        return
    assert False, "DataLoader.load() must be overridden"


if __name__ == "__main__":
    tests = [item for name, item in list(globals().items()) if name.startswith("test_")]
    for test in tests:
        test()
        print("PASS", test.__name__)
    print(f"All {len(tests)} tests passed")
