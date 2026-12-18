import pandas as pd
import streamlit as st

import config
from utils import artifact_table, classification_results, clear_caches, load_csv, load_model, mean_of

st.set_page_config(page_title="City Hotel (H2) Booking Demand", layout="wide")

st.title("City Hotel (H2) Booking Demand")
st.write(
    "End-to-end machine learning on the City Hotel bookings (H2, 79,330 bookings, July 2015 to August 2017): "
    "**regression** of the average daily rate (ADR), **classification** of cancellations (IsCanceled) "
    "and **clustering** of booking segments. Use the pages in the sidebar to explore the data, "
    "compare the models and make predictions with the saved models."
)

st.header("Selected models")
left, right = st.columns(2)

with left:
    st.subheader("Classification: IsCanceled")
    clf = classification_results().set_index("Model").loc[config.DEPLOYED_CLASSIFIER_NAME]
    st.markdown(f"**{config.DEPLOYED_CLASSIFIER_NAME}** ({clf['Source']})  \n"
                f"Selection rule: {config.CLF_SELECTION_RULE}.")
    a, b, c, d = st.columns(4)
    a.metric("CV accuracy", f"{mean_of(clf['CV Accuracy']):.3f}")
    b.metric("Test accuracy", f"{clf['Test Acc']:.3f}")
    c.metric("Test F1", f"{clf['Test F1']:.3f}")
    d.metric("Test ROC-AUC", f"{clf['Test ROC-AUC']:.3f}")

with right:
    st.subheader("Regression: ADR")
    reg = load_csv(config.REG_RESULTS / "regression_comparison.csv").set_index("Model").loc[config.DEPLOYED_REGRESSOR_NAME]
    st.markdown(f"**{config.DEPLOYED_REGRESSOR_NAME}**  \nSelection rule: {config.REG_SELECTION_RULE}.")
    a, b, c, d = st.columns(4)
    a.metric("CV MAE", f"{reg['CV MAE']:.2f} €")
    b.metric("Test MAE", f"{reg['Test MAE']:.2f} €")
    c.metric("Test RMSE", f"{reg['Test RMSE']:.2f} €")
    d.metric("Test R²", f"{reg['Test R2']:.3f}")

st.header("Saved artifacts")
st.write(
    "Predictions use these saved files; nothing is retrained when the app starts. "
    "Press **Load artifacts** to load (or reload, after retraining) the deployed models. "
    "To train new models, use the **Train** page."
)
if st.button("Load artifacts", type="primary"):
    clear_caches()
    loaded = []
    for path in [config.deployed_classifier(), config.DEPLOYED_REGRESSOR]:
        model = load_model(path)
        loaded.append(f"{path.relative_to(config.ROOT).as_posix()}: {type(model).__name__}")
    st.success("Loaded " + ", ".join(loaded))
table = artifact_table()

missing = table[~table["Found"]]
if len(missing):
    st.error(f"{len(missing)} artifact(s) missing. Run `python main.py collect-pretrained` (notebook models) or retrain on the Train page.")
st.dataframe(table, hide_index=True, width="stretch")
