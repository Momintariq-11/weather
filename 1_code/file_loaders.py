"""file_loaders.py - reads the CSV and JSON data files (DataLoader, CSVLoader, JSONLoader).

A bad file or a bad row is written to the error log and skipped; the program never crashes on it.
"""
import csv
import json
import logging

REQUIRED_FIELDS = ["id", "pm25", "wind_speed", "humidity"]


class DataLoader:
    """Base class. Each child class overrides load() for its own file type."""

    def __init__(self, path):
        self._path = path  # one underscore: the child classes also need it

    def load(self):
        raise NotImplementedError("Use CSVLoader or JSONLoader")

    def _keep_good_rows(self, rows):
        """Skip and log every row that is not a complete record."""
        good = []
        for number, row in enumerate(rows, start=1):
            if not isinstance(row, dict):
                logging.warning("%s record %d skipped: not a valid record", self._path, number)
            elif None in row:  # the csv module stores extra columns under the key None
                logging.warning("%s record %d skipped: too many columns", self._path, number)
            elif any(field not in row for field in REQUIRED_FIELDS):
                logging.warning("%s record %d skipped: a required field is missing", self._path, number)
            else:
                good.append(row)
        if not good:
            logging.error("%s has no usable records", self._path)
        return good


class CSVLoader(DataLoader):
    def load(self):
        """Return a list of dictionaries, one for each good row."""
        try:
            with open(self._path, newline="", encoding="utf-8-sig") as file:
                rows = []
                for row in csv.DictReader(file):
                    # A short row gets None for its missing columns. Remove them so the row is skipped.
                    rows.append({key: value for key, value in row.items() if value is not None})
        except FileNotFoundError:
            logging.error("File not found: %s", self._path)
            return []
        except (csv.Error, UnicodeDecodeError) as error:
            logging.error("%s is not a readable CSV file: %s", self._path, error)
            return []
        return self._keep_good_rows(rows)


class JSONLoader(DataLoader):
    def load(self):
        """Return a list of dictionaries, one for each good record."""
        try:
            with open(self._path, encoding="utf-8-sig") as file:
                rows = json.load(file)
        except FileNotFoundError:
            logging.error("File not found: %s", self._path)
            return []
        except (json.JSONDecodeError, UnicodeDecodeError) as error:
            logging.error("%s is not valid JSON: %s", self._path, error)
            return []
        if not isinstance(rows, list):
            logging.error("%s must contain a list of records", self._path)
            return []
        return self._keep_good_rows(rows)
