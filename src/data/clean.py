"""General cleaning of the raw City Hotel data: DatasetML.csv -> H2_cleaned.csv.

Converted from Preprocessing_General.ipynb, same steps in the same order:

1. strip spaces from text values
2. remove impossible or mistyped rows (ADR > 1000, more than 5 babies, 0 adults)
3. date columns: ArrivalDateFull, ReservationStatusDate, StatusMinusArrivalDate
4. "NULL" / "NA" / "" -> missing
5. fill missing values: Company -> HasCompany, Country -> "unknown", Children -> 0, Agent -> "0" (no agent)
6. row-level flags: IsDomestic, HasAgent
7. CountryGroup / AgentGroup (rare values -> "Other")

Steps 1-6 only look at one row at a time. Step 7 counts bookings over ALL rows, so it is computed
before any train/test split: task pipelines must drop CountryGroup / AgentGroup or rebuild them on train only.

    python -m src.data.clean            # writes src/data/H2_cleaned.csv

    from src.data.clean import load_raw, clean
    df = clean(load_raw())
"""
import numpy as np
import pandas as pd

from src.config import ROOT

RAW_PATH = ROOT / "DatasetML.csv"
CLEAN_PATH = ROOT / "src" / "data" / "H2_cleaned.csv"   # separate from the notebooks' H2_cleaned.csv in the root

MONTHS = {"January": 1, "February": 2, "March": 3, "April": 4, "May": 5, "June": 6, "July": 7,
          "August": 8, "September": 9, "October": 10, "November": 11, "December": 12}

MIN_BOOKINGS = 500   # Country / Agent values with fewer bookings become "Other" in CountryGroup / AgentGroup


def load_raw(path=RAW_PATH):
    return pd.read_csv(path)


def _strip(value):
    if isinstance(value, str):
        return value.strip()
    return value


def strip_text(df):
    """Remove leading / trailing spaces from every text value (the raw file pads them, e.g. "HB       ")."""
    df = df.copy()
    for col in df.columns:
        df[col] = df[col].map(_strip)
    return df


def remove_invalid_rows(df):
    """Rows that are impossible or clearly mistyped, each with a reason."""
    rules = {
        "ADR above 1000": df["ADR"] > 1000,          # one extreme value far above the next highest, a typo
        "More than 5 babies": df["Babies"] > 5,      # 9 and 10 babies are entry errors
        "0 adults": df["Adults"] == 0,               # a booking needs at least one adult
    }
    bad = pd.Series(False, index=df.index)
    for name, mask in rules.items():
        print(f"{name:20s} rows: {mask.sum():,}")
        bad = bad | mask
    print(f"removed {bad.sum():,} rows, rows left: {(~bad).sum():,}")
    return df[~bad].copy()


def add_dates(df):
    """Full arrival date, status date as a date, and days between them."""
    month_num = df["ArrivalDateMonth"].map(MONTHS)
    df["ArrivalDateFull"] = pd.to_datetime(
        df["ArrivalDateYear"].astype(str) + "-" + month_num.astype(str) + "-" + df["ArrivalDateDayOfMonth"].astype(str),
        format="%Y-%m-%d")
    df["ReservationStatusDate"] = pd.to_datetime(df["ReservationStatusDate"])
    df["StatusMinusArrivalDate"] = (df["ArrivalDateFull"] - df["ReservationStatusDate"]).abs().dt.days
    return df


def fill_missing(df):
    """Missing markers -> NaN, then fill each column with a value that has a meaning."""
    df = df.replace(["NULL", "NA", ""], np.nan)

    # having a company changes ADR and lead time, so keep the information as a flag instead of the ID
    df["HasCompany"] = df["Company"].notna().astype(int)
    df = df.drop(columns=["Company"])

    df["Country"] = df["Country"].fillna("unknown")            # only a few rows
    df["Children"] = df["Children"].fillna(0).astype(int)
    df["Agent"] = df["Agent"].fillna("0").astype(str)          # "0" = booked without an agent
    return df


def add_flags(df):
    """Flags built from the row itself."""
    df["IsDomestic"] = (df["Country"] == "PRT").astype(int)   # Portugal is the hotel's home country
    df["HasAgent"] = (df["Agent"] != "0").astype(int)
    return df


def add_groups(df, min_bookings=MIN_BOOKINGS):
    """Country / Agent with rare values grouped into "Other". Counted over all rows (see module docstring)."""
    for col, new_col in [("Country", "CountryGroup"), ("Agent", "AgentGroup")]:
        counts = df[col].value_counts()
        common = counts[counts >= min_bookings].index
        df[new_col] = df[col].where(df[col].isin(common), "Other")
    return df


def clean(raw):
    """Raw DatasetML rows -> the same columns, in the same order, as H2_cleaned.csv."""
    df = strip_text(raw)
    df = remove_invalid_rows(df)
    df = add_dates(df)
    df = fill_missing(df)
    df = add_flags(df)
    df = add_groups(df)

    df = df[["IsCanceled", "LeadTime", "ArrivalDateYear", "ArrivalDateMonth", "ArrivalDateWeekNumber",
             "ArrivalDateDayOfMonth", "StaysInWeekendNights", "StaysInWeekNights", "Adults", "Children", "Babies",
             "Meal", "Country", "MarketSegment", "DistributionChannel", "IsRepeatedGuest", "PreviousCancellations",
             "PreviousBookingsNotCanceled", "ReservedRoomType", "AssignedRoomType", "BookingChanges", "DepositType",
             "Agent", "DaysInWaitingList", "CustomerType", "ADR", "RequiredCarParkingSpaces",
             "TotalOfSpecialRequests", "ReservationStatus", "ReservationStatusDate", "ArrivalDateFull",
             "StatusMinusArrivalDate", "HasCompany", "IsDomestic", "CountryGroup", "HasAgent", "AgentGroup"]]
    assert df.isna().sum().sum() == 0, "missing values left after cleaning"
    return df


if __name__ == "__main__":
    cleaned = clean(load_raw())
    cleaned.to_csv(CLEAN_PATH, index=False)
    print(f"saved {CLEAN_PATH.name}: {cleaned.shape}")
