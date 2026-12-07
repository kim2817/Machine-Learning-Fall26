import json

import joblib
import pandas as pd
import streamlit as st


@st.cache_data
def load_csv(path):
    return pd.read_csv(path)


@st.cache_data
def load_json(path):
    with open(path) as f:
        return json.load(f)


@st.cache_resource
def load_model(path):
    model = joblib.load(path)
    if hasattr(model, "steps") and hasattr(model[-1], "get_xgb_params"):
        model[-1].set_params(device="cpu")
    return model


def show_figures(folder, cols=2):
    #shows every png in a folder
    files = sorted(folder.glob("*.png"))
    if not files:
        st.caption(f"No figures in {folder.name}/")
        return
    grid = st.columns(cols)
    for i, f in enumerate(files):
        grid[i % cols].image(str(f), caption=f.stem.replace("_", " "), width="stretch")

