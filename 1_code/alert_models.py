"""alert_models.py - everything that decides "Alert or Normal for tomorrow".

check_air() from the CCP, two simple rules, and two trained models (logistic regression, decision tree).
They are all tested on the same days, and the one with the lowest cost is chosen.
"""
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from data_cleaning import FEATURES

# One missed smog day is treated as being as bad as this many false alerts (see README)
MISSED_DAY_COST = 3


def check_air(pm25, wind_speed, humidity):
    """The function given in the CCP, unchanged."""
    if pm25 < 0 or pm25 > 1000:
        return "INVALID"
    score = 0
    if pm25 > 150:
        score += 2
    elif pm25 > 100:
        score += 1
    if wind_speed < 6:
        score += 1
    if humidity > 70:
        score += 1
    if score >= 3:
        return "ALERT"
    elif score == 2:
        return "ADVISORY"
    else:
        return "NORMAL"


def run_check_air(df):
    """Return the check_air() result for every row."""
    return [check_air(p, w, h) for p, w, h in zip(df["pm25"], df["wind_speed"], df["humidity"])]


def rule_1(df):
    """Alert if PM2.5 is above 150."""
    return ["A" if value > 150 else "N" for value in df["pm25"]]


def rule_2(df):
    """Alert if wind speed is below 6 km/h."""
    return ["A" if value < 6 else "N" for value in df["wind_speed"]]


class AlertModel:
    """Wraps one scikit-learn classifier."""

    def __init__(self, name, classifier):
        self.__name = name
        self.__classifier = classifier

    @property
    def name(self):
        return self.__name

    def train(self, df):
        """Learn tomorrow's label from today's readings."""
        self.__classifier.fit(df[FEATURES], df["tomorrow"])

    def predict(self, df):
        return list(self.__classifier.predict(df[FEATURES]))

    def predict_risk(self, df):
        """Risk score of Alert for each row, from 0 to 1."""
        column = list(self.__classifier.classes_).index("A")
        return self.__classifier.predict_proba(df[FEATURES])[:, column]


def make_models():
    """Alert days are rare, so class_weight='balanced' gives them more weight in training."""
    return [
        AlertModel("Logistic regression",
                   make_pipeline(StandardScaler(), LogisticRegression(class_weight="balanced"))),
        AlertModel("Decision tree",
                   DecisionTreeClassifier(max_depth=4, class_weight="balanced", random_state=42)),
    ]


def add_tomorrow(df):
    """Add the column 'tomorrow': the label of the next day in the same city.

    This is what the models predict. Days whose next day is unknown are dropped.
    """
    df = df.sort_values(["station", "date"])
    groups = df.groupby("station")
    df["tomorrow"] = groups["label"].shift(-1)
    is_next_day = groups["date"].shift(-1) - df["date"] == pd.Timedelta(days=1)
    return df[is_next_day & df["tomorrow"].notna()]


def split_by_date(df):
    """Train on the first 80 % of days and test on the last 20 %."""
    days = sorted(df["date"].unique())
    first_test_day = days[int(len(days) * 0.8)]
    return df[df["date"] < first_test_day], df[df["date"] >= first_test_day]


def evaluate(actual, predicted):
    """Accuracy and the two kinds of wrong decision."""
    pairs = list(zip(actual, predicted))
    correct = sum(a == p for a, p in pairs)
    missed = sum(a == "A" and p == "N" for a, p in pairs)
    false_alerts = sum(a == "N" and p == "A" for a, p in pairs)
    return {"accuracy": correct / len(pairs), "missed_smog_days": missed,
            "false_alerts": false_alerts, "cost": MISSED_DAY_COST * missed + false_alerts}


def predict_all(train, test, models):
    """Train the models, then return the predictions of every rule and model for the same test rows."""
    checks = ["A" if result == "ALERT" else "N" for result in run_check_air(test)]
    predictions = {"Rule 1 (PM2.5 > 150)": rule_1(test), "Rule 2 (wind < 6)": rule_2(test),
                   "check_air() = ALERT": checks}
    for model in models:
        model.train(train)
        predictions[model.name] = model.predict(test)
    return predictions


def compare_all(train, test, models):
    """Score the rules and models on the same test rows."""
    rows = [{"method": name, **evaluate(test["tomorrow"], result)}
            for name, result in predict_all(train, test, models).items()]
    return pd.DataFrame(rows)


def choose_model(table, models):
    """Return the trained model with the lowest cost."""
    costs = table.set_index("method")["cost"]
    return min(models, key=lambda model: costs[model.name])
