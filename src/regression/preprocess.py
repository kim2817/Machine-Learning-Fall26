"""Regression preprocessing and time-based split for ADR, starting from src/data/clean.py.

Converted from Regression/Preprocessing/preprocess.ipynb, same steps in the same order:

1. OnBooks: bookings already on the books for the same arrival date when this booking was made
2. drop exact duplicate rows
3. drop leakage columns and columns built on all rows
4. features built from a single row (MonthIdx, weekdays, TotalNights, TotalGuests, ...)
5. drop invalid rows (ADR <= 0, Complementary, Undefined, 0 nights, 0 guests)
6. time-based split: last 20% of bookings by arrival month = test (May - August 2017)
7. rare Country / Agent -> "Other", lists fitted on train only

Difference from the notebook: ADR stays in euros. Box-Cox is not stored in the data any more;
models that want it fit it themselves on their training rows (TransformedTargetRegressor).

    python -m src.regression.preprocess      # writes train.csv, test.csv, categories, folds to src/regression/data

    from src.regression.preprocess import build_split, make_cv
    train, test, categories = build_split()
"""
import json

import numpy as np
import pandas as pd

from src.config import ROOT
from src.data.clean import clean, load_raw

TARGET = "ADR"
TEST_SIZE = 0.2
MIN_SHARE = {"Country": 0.005, "Agent": 0.001}   # below this share of training bookings -> "Other"
OUT_DIR = ROOT / "src" / "regression" / "data"   # written by save_split; the app reads the category lists from here

MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]

# (first, last) validation MonthIdx of each forward-chaining CV fold; None = last training month
FOLDS = [(11, 13), (14, 15), (16, 17), (18, 19), (20, None)]

# known only after the booking is made, or decided by the hotel later
LEAKAGE = ["AssignedRoomType", "ReservationStatus", "ReservationStatusDate", "StatusMinusArrivalDate", "IsCanceled",
           "BookingChanges", "RequiredCarParkingSpaces", "DaysInWaitingList", "TotalOfSpecialRequests"]
DROP_OTHER = [
    "CountryGroup", "AgentGroup",   # built on all rows in clean.py, rebuilt on train only below
    "IsDomestic",                   # same information as Country == "PRT"
    "ArrivalDateDayOfMonth",        # no meaning on its own
]


def add_on_books(df):
    """OnBooks = bookings for the same arrival date made on an earlier day and not cancelled before this booking's day.
    Uses all rows (before duplicates / invalid rows are removed): those bookings really held a room."""
    arrival = pd.to_datetime(df["ArrivalDateFull"])
    df["BookedOn"] = arrival - pd.to_timedelta(df["LeadTime"], unit="D")      # day the booking was made
    # day the booking was cancelled (empty for bookings that were not cancelled)
    cancel_day = pd.to_datetime(df["ReservationStatusDate"]).where(df["ReservationStatus"] == "Canceled")

    booked_all = df["BookedOn"].to_numpy()
    on_books = np.zeros(len(df), dtype=int)
    for date in arrival.unique():
        same_date = (arrival == date).to_numpy()                 # all bookings for this arrival date
        booked_on = booked_all[same_date]
        cancelled_on = cancel_day[same_date].dropna().to_numpy()
        for i in np.where(same_date)[0]:
            day = booked_all[i]
            made_before = (booked_on < day).sum()                 # made on an earlier day
            cancelled_before = (cancelled_on < day).sum()         # ... and already cancelled before this day
            on_books[i] = max(made_before - cancelled_before, 0)
    df["OnBooks"] = on_books
    return df


def drop_duplicates(df):
    """Exact copies (mostly group / tour-operator bookings entered as many lines) add no new price information."""
    dup = df.duplicated()
    print(f"exact duplicate rows: {dup.sum():,} ({dup.mean():.1%})")
    return df[~dup].reset_index(drop=True)


def add_row_features(df):
    """Features computed from the booking itself."""
    month_num = df["ArrivalDateMonth"].map({m: i + 1 for i, m in enumerate(MONTHS)})
    df["MonthIdx"] = (df["ArrivalDateYear"] - 2015) * 12 + month_num - 7     # 0 = July 2015
    arrival = pd.to_datetime(df["ArrivalDateFull"])
    df["ArrivalWeekday"] = arrival.dt.dayofweek
    df["ArrivalDayOfYear"] = arrival.dt.dayofyear
    df["BookedMonth"] = df["BookedOn"].dt.month
    df["BookedWeekday"] = df["BookedOn"].dt.dayofweek
    df["TotalNights"] = df["StaysInWeekendNights"] + df["StaysInWeekNights"]
    df["TotalGuests"] = df["Adults"] + df["Children"] + df["Babies"]
    df = df.drop(columns=["ArrivalDateFull", "BookedOn"])
    assert df["MonthIdx"].min() == 0
    return df


def drop_invalid_rows(df):
    """Rows whose price is not a real room price, or that are not a real stay."""
    masks = {
        "ADR = 0": df[TARGET] <= 0,
        "Complementary": df["MarketSegment"] == "Complementary",
        "Undefined segment": df["MarketSegment"] == "Undefined",
        "Undefined channel": df["DistributionChannel"] == "Undefined",
        "0 nights": df["TotalNights"] == 0,
        "0 guests": df["TotalGuests"] == 0,
    }
    bad = pd.Series(False, index=df.index)
    for name, mask in masks.items():
        print(f"{name:18}: {mask.sum():4} rows")
        bad = bad | mask
    print(f"removed {bad.sum()} rows (overlaps counted once), rows left: {(~bad).sum():,}")
    return df[~bad].reset_index(drop=True)


def time_split(df):
    """Sort by arrival month and cut so that about the last 20% of bookings are the test set. No month is shared."""
    df = df.sort_values("MonthIdx", kind="stable").reset_index(drop=True)
    cut = df["MonthIdx"].iloc[int(len(df) * (1 - TEST_SIZE))]     # first month of the test set
    is_test = df["MonthIdx"] >= cut
    train = df[~is_test].copy()
    test = df[is_test].copy()
    assert train["MonthIdx"].max() < test["MonthIdx"].min()
    print(f"train: {len(train):,} rows, months {train['MonthIdx'].min()} to {train['MonthIdx'].max()} | "
          f"test: {len(test):,} rows, months {test['MonthIdx'].min()} to {test['MonthIdx'].max()}")
    return train, test


def group_rare(train, test):
    """Country / Agent values below MIN_SHARE of the training bookings -> "Other". Lists come from train only."""
    categories = {}
    for col in ["Country", "Agent"]:
        share = train[col].value_counts(normalize=True)
        keep = sorted(share[share >= MIN_SHARE[col]].index)
        categories[col] = keep
        train[col] = train[col].where(train[col].isin(keep), "Other")
        test[col] = test[col].where(test[col].isin(keep), "Other")
        print(f"{col}: {len(share)} in train -> {len(keep)} kept + Other")
    return train, test, categories


def build_split(raw=None):
    """Raw DatasetML rows -> (train, test, categories). ADR is in euros, both parts sorted by arrival month."""
    if raw is None:
        raw = load_raw()
    df = clean(raw)
    df = add_on_books(df)
    df = drop_duplicates(df)
    df = df.drop(columns=LEAKAGE + DROP_OTHER)
    df = add_row_features(df)
    df = drop_invalid_rows(df)
    train, test = time_split(df)
    train, test, categories = group_rare(train, test)

    assert train.isna().sum().sum() == 0 and test.isna().sum().sum() == 0
    assert list(train.columns) == list(test.columns)
    return train, test, categories


def cv_folds(train_months):
    """FOLDS with the last fold ending at the last training month."""
    last = int(np.max(train_months))
    folds = []
    for first, end in FOLDS:
        if end is None:
            end = last
        folds.append((first, end))
    return folds


def make_cv(train_months):
    """Forward-chaining folds as (training rows, validation rows): each fold trains only on earlier months."""
    t = np.asarray(train_months)
    cv = []
    for first, last in cv_folds(t):
        train_rows = np.where(t < first)[0]
        val_rows = np.where((t >= first) & (t <= last))[0]
        cv.append((train_rows, val_rows))
    return cv


def save_split(train, test, categories, out_dir=OUT_DIR):
    """Write the split, the kept Country / Agent lists and the folds, so the app uses the same categories
    as the models trained on this split."""
    out_dir.mkdir(parents=True, exist_ok=True)
    train.to_csv(out_dir / "train.csv", index=False)
    test.to_csv(out_dir / "test.csv", index=False)
    with (out_dir / "regression_categories.json").open("w", encoding="utf-8") as f:
        json.dump(categories, f, indent=1)
    with (out_dir / "cv_folds.json").open("w", encoding="utf-8") as f:
        json.dump(cv_folds(train["MonthIdx"]), f)
    print(f"saved to {out_dir}: train {train.shape}, test {test.shape}")


if __name__ == "__main__":
    train, test, categories = build_split()
    save_split(train, test, categories)
