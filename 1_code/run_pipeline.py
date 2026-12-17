"""run_pipeline.py - the main program. Runs every step in order and fills the outputs folder.

Steps: load the file -> check the values -> clean -> averages -> train and compare models -> plots -> report
Run:  python run_pipeline.py   (works offline, it only reads data/pakistan_daily.csv)
"""
import json
import logging
import os
import sys
from collections import Counter

import pandas as pd

from data_cleaning import alert_percentage, clean, group_average, month_average
from file_loaders import CSVLoader, JSONLoader
from alert_models import add_tomorrow, choose_model, compare_all, make_models, run_check_air, split_by_date
from air_classes import AirReading, AlertRecord, Station
from make_plots import make_all_plots

DATA_FILE = "data/pakistan_daily.csv"
SAMPLE_FILE = "data/ccp_sample.json"
PLOTS = "outputs/plots"


def show_ccp_sample():
    """Run the 12 CCP sample rows through the same code. This also shows JSON loading."""
    df, medians = clean(JSONLoader(SAMPLE_FILE).load())
    if df.empty:
        print("CCP sample could not be loaded, see outputs/error_log.txt")
        return
    print(f"CCP sample: {len(df)} clean readings, median PM2.5 {medians['pm25']:g}, "
          f"median wind {medians['wind_speed']:g}, check_air counts {dict(Counter(run_check_air(df)))}")


def save_report(test, risks, predictions):
    """Write air_alert_report.csv: city-days from highest to lowest predicted risk."""
    stations = {}
    rows = []
    for row, risk, predicted in zip(test.to_dict("records"), risks, predictions):
        reading = AirReading(row["id"], row["pm25"], row["wind_speed"], row["humidity"],
                             row["station"], str(row["date"].date()))
        record = AlertRecord(reading, row["tomorrow"], risk)  # the label here is tomorrow's
        if reading.station not in stations:
            stations[reading.station] = Station(reading.station)
        stations[reading.station].add_record(record)
        rows.append({**record.to_dict(), "predicted": predicted, "risk": round(record.risk, 4)})

    ranking = sorted(stations.values(), key=lambda station: station.average_risk(), reverse=True)
    place = {station.name: number for number, station in enumerate(ranking, start=1)}

    report = pd.DataFrame(rows).rename(columns={"label": "actual_tomorrow", "predicted": "predicted_tomorrow"})
    report["station_rank"] = report["station"].map(place)
    report = report.sort_values("risk", ascending=False)
    report.insert(0, "rank", range(1, len(report) + 1))
    report.to_csv("outputs/air_alert_report.csv", index=False)

    print("\nCities ranked by average predicted risk:")
    for station in ranking:
        print(f"  {place[station.name]:2}. {station.name:15} {station.average_risk():.3f}")


def main():
    os.chdir(os.path.dirname(os.path.abspath(__file__)))  # works from any folder
    os.makedirs(PLOTS, exist_ok=True)
    logging.basicConfig(filename="outputs/error_log.txt", filemode="w", level=logging.INFO,
                        format="%(asctime)s %(levelname)s %(message)s", encoding="utf-8")
    logging.getLogger("matplotlib").setLevel(logging.WARNING)  # keep plot messages out of our log
    show_ccp_sample()

    # Load, validate and clean
    rows = CSVLoader(DATA_FILE).load()
    df, medians = clean(rows)
    if df.empty:
        sys.exit("No data to analyse. Run download_dataset.py first, then see outputs/error_log.txt")
    df.to_csv("outputs/cleaned_dataset.csv", index=False)
    print(f"\nReal dataset: {len(rows)} rows loaded, {len(df)} kept, {alert_percentage(df):.1f} % Alert")

    # Analyse
    by_label = group_average(df, "label").round(2)
    summary = {"medians": medians.round(2).to_dict(),
               "alert_percentage": round(alert_percentage(df), 2),
               "by_label": by_label.to_dict("index"),
               "by_station": group_average(df, "station").round(2).to_dict("index"),
               "by_month": month_average(df).round(2).to_dict("index")}
    with open("outputs/summary.json", "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)
    print(by_label)

    # Model: predict tomorrow's label from today's readings
    pairs = add_tomorrow(df)
    train, test = split_by_date(pairs)
    for name, part in [("Training", train), ("Testing", test)]:
        counts = part["tomorrow"].value_counts()
        print(f"{name}: {len(part)} city-days, {counts.get('A', 0)} Alert and {counts.get('N', 0)} Normal, "
              f"{part['date'].min().date()} to {part['date'].max().date()}")
    models = make_models()
    table = compare_all(train, test, models)
    table.round(4).to_csv("outputs/model_comparison.csv", index=False)
    print("\nResults on the test city-days:")
    print(table.round(3).to_string(index=False))
    best = choose_model(table, models)
    print(f"Selected model: {best.name}")

    # Visualise and report
    print("\nPlots:")
    for line in make_all_plots(df, pairs, table, PLOTS):
        print("  " + line)
    save_report(test, best.predict_risk(test), best.predict(test))
    print("\nAll results are in the outputs folder.")


if __name__ == "__main__":
    main()
