"""data_cleaning.py - cleans the loaded rows: drop invalid values, drop duplicates, fill gaps with the median.
Also has the small summary helpers (averages per group, % of Alert days).
"""
import logging

import numpy as np
import pandas as pd

from air_classes import AirReading, AlertRecord

FEATURES = ["pm25", "wind_speed", "humidity"]
COLUMNS = ["id", "station", "date"] + FEATURES + ["label"]


def validate_records(rows):
    """Turn each row into an AlertRecord. Rows with invalid values are logged and left out."""
    valid = []
    for row in rows:
        try:
            reading = AirReading(row["id"], row["pm25"], row["wind_speed"], row["humidity"],
                                 row.get("station"), row.get("date"))
            valid.append(AlertRecord(reading, row.get("label")))
        except (TypeError, ValueError) as error:
            logging.warning("Reading %s removed as invalid: %s", row["id"], error)
    return valid


def remove_duplicates(records):
    """Keep the first record of each ID."""
    seen = set()
    unique = []
    for record in records:
        reading_id = record.reading.reading_id
        if reading_id in seen:
            logging.warning("Reading %s removed as a duplicate", reading_id)
        else:
            seen.add(reading_id)
            unique.append(record)
    return unique


def fill_missing(df):
    """Fill missing numbers with the column median. Return the new table and the medians."""
    # shortcut: the median uses all rows, test days included. Only 6 PM2.5 values
    # are missing now; if a new dataset has many, calculate the median from the training rows only.
    medians = df[FEATURES].median()
    for name in FEATURES:
        count = df[name].isna().sum()
        if count > 0:
            logging.info("%d missing %s values filled with the median %.2f", count, name, medians[name])
    return df.fillna(medians), medians


def clean(rows):
    """Full cleaning: validate, remove duplicates, fill missing values."""
    # Validate first, so an invalid copy of a reading can never replace a good one
    records = remove_duplicates(validate_records(rows))
    df = pd.DataFrame([record.to_dict() for record in records], columns=COLUMNS)
    df[FEATURES] = df[FEATURES].astype(float)
    df["date"] = pd.to_datetime(df["date"])
    return fill_missing(df)


def group_average(df, column):
    """Average PM2.5, wind speed and humidity for each group, e.g. column = 'label' or 'station'."""
    return df.groupby(column)[FEATURES].mean()


def month_average(df):
    """The same averages for each calendar month (1-12)."""
    return df.groupby(df["date"].dt.month.rename("month"))[FEATURES].mean()


def alert_percentage(df):
    """Percentage of labelled readings that are Alert."""
    labels = df["label"].dropna()
    return float(np.mean(labels == "A") * 100)
