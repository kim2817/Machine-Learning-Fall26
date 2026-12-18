import pandas as pd
import streamlit as st

import config
from utils import load_csv, show_figures

st.set_page_config(page_title="Dataset", layout="wide")
st.title("Dataset")

raw = load_csv(config.RAW_DATA)
clean = load_csv(config.CLEAN_DATA)

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Raw bookings", f"{len(raw):,}")
c2.metric("Raw columns", raw.shape[1])
c3.metric("Exact duplicate rows", f"{raw.duplicated().sum():,}")
c4.metric("After cleaning", f"{len(clean):,}")
c5.metric("Cancellation rate", f"{clean['IsCanceled'].mean():.1%}")

overview, columns, stats, targets, eda = st.tabs(
    ["Sample", "Columns", "Summary statistics", "Targets", "EDA figures"])

with overview:
    which = st.radio("Data", ["Raw (H2.csv)", "Cleaned"], horizontal=True)
    st.dataframe((raw if which.startswith("Raw") else clean).head(50), width="stretch")

with columns:
    st.write("Type, missing values and cardinality of every raw column.")
    info = pd.DataFrame({
        "dtype": raw.dtypes.astype(str),
        "missing": raw.isna().sum(),
        "missing %": (raw.isna().mean() * 100).round(2),
        "unique values": raw.nunique(),
        "example": raw.iloc[0].astype(str),
    })
    st.dataframe(info, width="stretch")

with stats:
    st.subheader("Numeric columns")
    st.dataframe(raw.describe().T, width="stretch")
    st.subheader("Categorical columns")
    st.dataframe(raw.select_dtypes(exclude="number").describe().T, width="stretch")

with targets:
    left, right = st.columns(2)
    with left:
        st.subheader("IsCanceled (classification target)")
        counts = clean["IsCanceled"].map({0: "Not canceled", 1: "Canceled"}).value_counts()
        st.bar_chart(counts)
    with right:
        st.subheader("ADR (regression target)")
        adr = clean["ADR"].clip(upper=clean["ADR"].quantile(0.995))
        bins = pd.cut(adr, bins=40)
        hist = bins.value_counts().sort_index()
        hist.index = [f"{iv.left:.0f}" for iv in hist.index]
        st.bar_chart(hist)
        st.caption(f"Median {clean['ADR'].median():.2f} €, mean {clean['ADR'].mean():.2f} €; top 0.5% clipped for the plot.")

with eda:
    st.subheader("Exploratory analysis")
    show_figures(config.EDA_FIGS)
    st.subheader("Clustering preprocessing")
    show_figures(config.CLU_FIGS)
