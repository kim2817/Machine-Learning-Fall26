"""Turns one booking (raw H2 fields) into the exact input frame each saved model expects.

No Streamlit in here, so a CLI (main.py predict ...) can reuse the same code.
Nothing is refitted: the classifiers are full sklearn pipelines, and the regressor's
category lists come from its training split (src/regression/data/train.csv, written by src/regression/preprocess.py).
"""
from datetime import date, timedelta
import json

import pandas as pd

import config

MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]

# columns that were pandas categories when the XGBoost regressor was trained
REG_CATEGORICAL = ["Meal", "Country", "MarketSegment", "DistributionChannel", "IsRepeatedGuest",
                   "ReservedRoomType", "DepositType", "CustomerType", "HasCompany", "Agent"]


def week_number(arrival: date) -> int:
    """H2's ArrivalDateWeekNumber: weeks start on Sunday and week 1 is the week holding 1 January
    (not ISO weeks; checked against all 793 arrival dates in the data)."""
    jan1_offset = (date(arrival.year, 1, 1).weekday() + 1) % 7   # days from the Sunday before 1 Jan
    return (arrival.timetuple().tm_yday - 1 + jan1_offset) // 7 + 1


def _arrival_fields(arrival: date):
    return {
        "ArrivalDateYear": arrival.year,
        "ArrivalDateMonth": MONTHS[arrival.month - 1],
        "ArrivalDateWeekNumber": week_number(arrival),
        "ArrivalDateDayOfMonth": arrival.day,
    }


# ---------- classification ----------

def classification_frame(booking: dict, feature_names, schema: dict) -> pd.DataFrame:
    """Raw booking -> the columns the classification pipelines were fitted on.

    Engineered columns are rebuilt the same way as in Preprocessing_General.ipynb:
    IsDomestic = Country is PRT, CountryGroup / AgentGroup = value if it was a common one else "Other",
    HasAgent = Agent is not "0" (no agent).
    """
    row = dict(booking)
    row.update(_arrival_fields(booking["arrival_date"]))
    country, agent = booking["Country"], str(booking["Agent"])
    row["IsDomestic"] = int(country == "PRT")
    row["HasAgent"] = int(agent != "0")
    if "CountryGroup" in schema:
        row["CountryGroup"] = country if country in schema["CountryGroup"]["options"] else "Other"
    if "AgentGroup" in schema:
        row["AgentGroup"] = agent if agent in schema["AgentGroup"]["options"] else "Other"
    return pd.DataFrame([{c: row[c] for c in feature_names}])


# ---------- regression ----------

def load_regression_reference():
    """Category lists of the training split the regressor was fitted on.

    Rebuilt exactly like Regression/XGBoost/preprocess.ipynb does it: astype("category") on train.csv.
    ADR in this train.csv is in euros (not Box-Cox), but only the feature columns are used here.
    """
    train = pd.read_csv(config.REG_TRAIN_CSV, dtype={"Agent": str})
    for col in REG_CATEGORICAL:
        train[col] = train[col].astype("category")
    with open(config.REG_CATEGORIES) as f:
        kept = json.load(f)  # Country / Agent values kept on the training split, the rest is "Other"
    return {
        "categories": {c: train[c].cat.categories for c in REG_CATEGORICAL},
        "kept": kept,
        "onbooks_median": int(train["OnBooks"].median()),
    }


def _regression_row(booking: dict, ref: dict) -> dict:
    """Raw booking -> one row with every column of src/regression/data/train.csv
    (same formulas as src/regression/preprocess.py)."""
    arrival = booking["arrival_date"]
    booked_on = arrival - timedelta(days=int(booking["LeadTime"]))
    row = dict(booking)
    row.update(_arrival_fields(arrival))
    row.update({
        "MonthIdx": (arrival.year - 2015) * 12 + arrival.month - 7,   # 0 = July 2015
        "ArrivalWeekday": arrival.weekday(),
        "ArrivalDayOfYear": arrival.timetuple().tm_yday,
        "BookedMonth": booked_on.month,
        "BookedWeekday": booked_on.weekday(),
        "TotalNights": booking["StaysInWeekendNights"] + booking["StaysInWeekNights"],
        "TotalGuests": booking["Adults"] + booking["Children"] + booking["Babies"],
        "HasAgent": int(str(booking["Agent"]) != "0"),
    })
    for col in ("Country", "Agent"):
        value = str(row[col])
        row[col] = value if value in ref["kept"][col] else "Other"
    return row


def regression_raw_frame(booking: dict, feature_names, ref: dict) -> pd.DataFrame:
    """Raw booking -> the train.csv columns a main.py Linear / Random Forest pipeline was fitted on.
    The pipeline does its own encoding, so the values stay as they are in train.csv.
    Values never seen in training are refused, as for XGBoost (the pipelines would silently guess)."""
    row = _regression_row(booking, ref)
    for col in REG_CATEGORICAL:
        if col in feature_names and row[col] not in ref["categories"][col]:
            raise ValueError(f"{col}={row[col]!r} was never seen in the regression training data")
    return pd.DataFrame([{c: row[c] for c in feature_names}])


def regression_frame(booking: dict, feature_names, ref: dict) -> pd.DataFrame:
    """Raw booking -> the 25 engineered columns of the XGBoost regressor, with the training categories."""
    row = _regression_row(booking, ref)
    frame = pd.DataFrame([{c: row[c] for c in feature_names}])
    for col in REG_CATEGORICAL:
        cats = ref["categories"][col]
        value = frame[col].iloc[0]
        if pd.api.types.is_numeric_dtype(cats.dtype):
            value = int(value)
        frame[col] = pd.Categorical([value], categories=cats)
        if frame[col].isna().any():
            raise ValueError(f"{col}={value!r} was never seen in the regression training data")
    return frame
