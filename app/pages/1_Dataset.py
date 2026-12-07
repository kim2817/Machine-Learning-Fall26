import streamlit as st

import config
from utils import load_csv, show_figures

st.title("Dataset")

raw = load_csv(config.RAW_DATA)
clean = load_csv(config.CLEAN_DATA)

c1, c2, c3 = st.columns(3)
c1.metric("Raw bookings", f"{len(raw):,}")
c2.metric("After cleaning", f"{len(clean):,}")
c3.metric("Cancellation rate", f"{clean['IsCanceled'].mean():.1%}")

st.subheader("Cleaned data sample")
st.dataframe(clean.head(20))

st.subheader("Numeric summary")
st.dataframe(clean.describe().T)

st.subheader("EDA figures")
show_figures(config.EDA_FIGS)
