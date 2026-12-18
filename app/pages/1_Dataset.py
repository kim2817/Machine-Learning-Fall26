import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

import config
from utils import load_csv, show_figures

st.set_page_config(page_title="Dataset", layout="wide")
st.title("Dataset")

raw = load_csv(config.RAW_DATA)
# H2 writes missing Agent / Company as the text "NULL": count them as missing like the empty cells
raw = raw.replace(r"^\s*NULL\s*$", pd.NA, regex=True)
clean = load_csv(config.CLEAN_DATA)

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Raw bookings", f"{len(raw):,}")
c2.metric("Raw columns", raw.shape[1])
c3.metric("Exact duplicate rows", f"{raw.duplicated().sum():,}")
c4.metric("After cleaning", f"{len(clean):,}")
c5.metric("Cancellation rate (cleaned)", f"{clean['IsCanceled'].mean():.1%}")

which = st.radio("Data shown in the tabs below",
                 ["Raw (H2.csv)", "Cleaned (H2_cleaned.csv)"], horizontal=True,
                 help="Raw = the original City Hotel file. Cleaned = after Preprocessing_General.ipynb "
                      "(missing values filled, Company -> HasCompany, engineered columns added).")
data = raw if which.startswith("Raw") else clean
label = "raw" if which.startswith("Raw") else "cleaned"

overview, columns, stats, targets, eda = st.tabs(
    ["Sample", "Columns", "Summary statistics", "Targets", "EDA figures"])

with overview:
    st.caption(f"First 50 {label} rows ({len(data):,} rows, {data.shape[1]} columns).")
    st.dataframe(data.head(50), width="stretch")

with columns:
    st.write(f"Type, missing values and cardinality of every {label} column.")
    info = pd.DataFrame({
        "dtype": data.dtypes.astype(str),
        "missing": data.isna().sum(),
        "missing %": (data.isna().mean() * 100).round(2),
        "unique values": data.nunique(),
        "example": data.iloc[0].astype(str),
    })
    st.dataframe(info, width="stretch")
    st.caption(f"{int(data.isna().sum().sum()):,} missing cells in total.")

with stats:
    st.subheader(f"Numeric columns ({label})")
    st.dataframe(data.describe().T, width="stretch")
    st.subheader(f"Categorical columns ({label})")
    st.dataframe(data.select_dtypes(exclude="number").describe().T, width="stretch")

with targets:
    left, right = st.columns(2)
    with left:
        st.subheader(f"IsCanceled (classification target, {label})")
        counts = data["IsCanceled"].map({0: "Not canceled", 1: "Canceled"}).value_counts()
        st.bar_chart(counts)
        st.caption(f"{data['IsCanceled'].mean():.1%} of {len(data):,} bookings canceled.")
    with right:
        st.subheader(f"ADR (regression target, {label})")
        adr = data["ADR"]
        cap = adr.quantile(0.995)
        counts, edges = np.histogram(adr.clip(upper=cap), bins=40)
        hist = pd.DataFrame({"from": edges[:-1], "to": edges[1:], "bookings": counts})
        chart = alt.Chart(hist).mark_bar(binSpacing=1).encode(
            x=alt.X("from:Q", title="ADR (€)", scale=alt.Scale(nice=False)), x2="to:Q",
            y=alt.Y("bookings:Q", title="Bookings", scale=alt.Scale(domainMin=0)), y2=alt.datum(0),   # bars start at 0
            tooltip=[alt.Tooltip("from:Q", title="from (€)", format=".0f"),
                     alt.Tooltip("to:Q", title="to (€)", format=".0f"), alt.Tooltip("bookings:Q", format=",")])
        st.altair_chart(chart, width="stretch")

with eda:
    st.subheader("Exploratory analysis")
    show_figures(config.EDA_FIGS)
    st.subheader("Clustering preprocessing")
    show_figures(config.CLU_FIGS)
