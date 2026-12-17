"""air_classes.py - our three classes from the CCP class diagram: AirReading, AlertRecord, Station.

The setters check every value, so a wrong reading (like PM2.5 = -999) cannot get into the data.
"""
from datetime import date as Date

# Text that means "the station sent no value"
MISSING_VALUES = ["", "-", "--", "–", "NA", "NaN", "null", "None"]


def to_number(value, name, low, high):
    """Return value as a float, or None if it is missing. Raise ValueError if it is not valid."""
    if value is None or str(value).strip() in MISSING_VALUES:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} is not a number: {value!r}")
    if not low <= number <= high:
        raise ValueError(f"{name} = {number:g} is outside the valid range {low}-{high}")
    return number


class AirReading:
    """One daily reading from one station. The setters refuse invalid values."""

    def __init__(self, reading_id, pm25, wind_speed, humidity, station="Unknown", date=None):
        if not str(reading_id or "").strip():
            raise ValueError("reading ID is missing")
        self.__reading_id = str(reading_id).strip()
        self.__station = station or "Unknown"
        self.__date = Date.fromisoformat(date) if date else None  # ValueError if the date is wrong
        # These three lines call the setters below, so the values are checked
        self.pm25 = pm25
        self.wind_speed = wind_speed
        self.humidity = humidity

    @property
    def reading_id(self):
        return self.__reading_id

    @property
    def station(self):
        return self.__station

    @property
    def date(self):
        return self.__date

    @property
    def pm25(self):
        return self.__pm25

    @pm25.setter
    def pm25(self, value):
        self.__pm25 = to_number(value, "PM2.5", 0, 1000)

    @property
    def wind_speed(self):
        return self.__wind_speed

    @wind_speed.setter
    def wind_speed(self, value):
        self.__wind_speed = to_number(value, "Wind speed", 0, 150)

    @property
    def humidity(self):
        return self.__humidity

    @humidity.setter
    def humidity(self, value):
        self.__humidity = to_number(value, "Humidity", 0, 100)


class AlertRecord:
    """A reading together with its label (A or N) and its predicted alert risk."""

    def __init__(self, reading, label=None, risk=None):
        self.__reading = reading
        self.label = label
        self.risk = risk

    @property
    def reading(self):
        return self.__reading

    @property
    def label(self):
        return self.__label

    @label.setter
    def label(self, value):
        if value is None or str(value).strip() in MISSING_VALUES:
            self.__label = None  # unknown label
        elif value in ("A", "N"):
            self.__label = value
        else:
            raise ValueError(f"label must be A or N, not {value!r}")

    @property
    def risk(self):
        return self.__risk

    @risk.setter
    def risk(self, value):
        self.__risk = to_number(value, "Risk", 0, 1)

    def to_dict(self):
        """Return the record as a plain dictionary, ready for Pandas."""
        r = self.__reading
        return {"id": r.reading_id, "station": r.station, "date": r.date, "pm25": r.pm25,
                "wind_speed": r.wind_speed, "humidity": r.humidity, "label": self.__label}


class Station:
    """A monitoring station and the alert records that belong to it."""

    def __init__(self, name):
        if not name:
            raise ValueError("station name is missing")
        self.__name = name
        self.__records = []

    @property
    def name(self):
        return self.__name

    def add_record(self, record):
        if record.reading.station != self.__name:
            raise ValueError(f"{record.reading.reading_id} does not belong to {self.__name}")
        self.__records.append(record)

    def average_risk(self):
        """Mean predicted risk of all records at this station."""
        if not self.__records:
            return 0.0
        return sum(record.risk for record in self.__records) / len(self.__records)
