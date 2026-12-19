"""Clustering preprocessing, starting from src/data/clean.py.

Converted from Clustering/preprocessing.ipynb (the EDA plots stay in the notebook), same steps in the same order:

1. drop the 2 bookings with MarketSegment "Undefined"
2. new columns: TotalNights, TotalGuests (adults + children), Segment (Aviation merged into Corporate)
3. keep the 7 source variables chosen there: LeadTime, TotalNights, TotalGuests, ADR, TotalOfSpecialRequests,
   IsRepeatedGuest, Segment (redundant, leaking and outcome-proxy columns are dropped, see the notebook's table)
4. LeadTime, TotalNights, TotalOfSpecialRequests: log(1 + x); then every numeric column is z-scored
5. IsRepeatedGuest stays 0/1, Segment is one-hot divided by sqrt(2), so two segments are 1 apart

Clustering has no train / test split, so the scaler is fitted on all bookings (no labels are involved).
`info` keeps every raw column of the same rows in the same order; it is only used to describe the clusters
(IsCanceled is in it for the leakage check, never as an input).

    python -m src.clustering.preprocess      # writes X.csv, info.csv and scaler.joblib to src/clustering/data
"""
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.config import ROOT
from src.data.clean import clean, load_raw

OUT_DIR = ROOT / "src" / "clustering" / "data"   # the app reads X.csv and info.csv from here

NUM_LOG = ["LeadTime", "TotalNights", "TotalOfSpecialRequests"]   # right skewed: log(1 + x) before scaling
NUM_LIN = ["ADR", "TotalGuests"]                                  # z-score only
BIN = ["IsRepeatedGuest"]
SEGMENTS = ["Complementary", "Corporate", "Direct", "Groups", "Offline TA/TO", "Online TA"]
MODEL_COLS = NUM_LOG + NUM_LIN + BIN + SEGMENTS


def add_features(df):
    """Drop the Undefined segment and add the columns the clusters are built from."""
    df = df[df["MarketSegment"] != "Undefined"].reset_index(drop=True)
    df["TotalNights"] = df["StaysInWeekendNights"] + df["StaysInWeekNights"]
    df["TotalGuests"] = df["Adults"] + df["Children"]                       # babies don't pay or take a bed
    df["Segment"] = df["MarketSegment"].replace({"Aviation": "Corporate"})  # both get business rates
    return df


def numeric_part(info):
    """The numeric model columns before scaling: log(1 + x) for the skewed ones."""
    return np.log1p(info[NUM_LOG]).join(info[NUM_LIN])


def fit_scaler(info):
    return StandardScaler().fit(numeric_part(info))


def transform(info, scaler):
    """Raw rows -> the 12 model columns, in MODEL_COLS order."""
    X = pd.DataFrame(scaler.transform(numeric_part(info)), columns=NUM_LOG + NUM_LIN, index=info.index)
    X["IsRepeatedGuest"] = info["IsRepeatedGuest"].astype(float)
    for segment in SEGMENTS:
        X[segment] = (info["Segment"] == segment).astype(float) / np.sqrt(2)
    return X[MODEL_COLS]


def build_data(raw=None):
    """Raw DatasetML rows -> (X, info, scaler). X = scaled model columns, info = raw columns of the same rows."""
    if raw is None:
        raw = load_raw()
    info = add_features(clean(raw))
    scaler = fit_scaler(info)
    X = transform(info, scaler)
    print(f"clustering data: {X.shape[0]:,} bookings, {X.shape[1]} model columns")
    return X, info, scaler


def save_data(X, info, scaler, out_dir=OUT_DIR):
    out_dir.mkdir(parents=True, exist_ok=True)
    X.to_csv(out_dir / "X.csv", index=False)
    info.to_csv(out_dir / "info.csv", index=False)
    joblib.dump(scaler, out_dir / "scaler.joblib")   # turns a new booking into the model columns
    print(f"saved to {out_dir}: X {X.shape}, info {info.shape}")


if __name__ == "__main__":
    X, info, scaler = build_data()
    save_data(X, info, scaler)
