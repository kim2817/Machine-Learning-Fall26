import streamlit as st

import config
from utils import booking_form, load_csv, load_json, load_model, show_figures

st.title("Classification: IsCanceled")
tab_pred, tab_comp, tab_tune = st.tabs(["Predict", "Model comparison", "Tuning"])
