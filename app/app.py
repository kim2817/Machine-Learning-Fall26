import pandas as pd
import streamlit as st

import config
from utils import (artifact_table, classification_results, clear_caches, clustering_results, load_model, mean_of,
                   regression_results)

st.set_page_config(page_title="City Hotel (H2) Booking Demand", layout="wide")

st.title("City Hotel (H2) Booking Demand")

st.header("Selected models")
left, right = st.columns(2)

with left:
    st.subheader("Classification: IsCanceled")
    clf = classification_results().set_index("Model").loc[config.DEPLOYED_CLASSIFIER_NAME]
    st.markdown(f"**{config.DEPLOYED_CLASSIFIER_NAME}** ({clf['Source']})")
    a, b, c, d = st.columns(4)
    a.metric("CV accuracy", f"{mean_of(clf['CV Accuracy']):.3f}")
    b.metric("Test accuracy", f"{clf['Test Acc']:.3f}")
    c.metric("Test F1", f"{clf['Test F1']:.3f}")
    d.metric("Test ROC-AUC", f"{clf['Test ROC-AUC']:.3f}")

with right:
    st.subheader("Regression: ADR")
    reg = regression_results().set_index("Model").loc[config.DEPLOYED_REGRESSOR_NAME]
    st.markdown(f"**{config.DEPLOYED_REGRESSOR_NAME}**  \nSelection rule: {config.REG_SELECTION_RULE}.")
    a, b, c, d = st.columns(4)
    a.metric("CV MAE", f"{reg['CV MAE']:.2f} €")
    b.metric("Test MAE", f"{reg['Test MAE']:.2f} €")
    c.metric("Test RMSE", f"{reg['Test RMSE']:.2f} €")
    d.metric("Test R²", f"{reg['Test R2']:.3f}")

st.subheader("Clustering: guest segments")
scores, clusters = clustering_results()
st.markdown(f"**{config.DEPLOYED_CLUSTERER_NAME}**  \nSelection rule: {config.CLU_SELECTION_RULE}.")
a, b, c, d = st.columns(4)
a.metric("Clusters", len(clusters))
b.metric("Silhouette", f"{scores['silhouette']:.3f}", help="Higher is better (-1 to 1).")
c.metric("Davies-Bouldin", f"{scores['davies_bouldin']:.3f}", help="Lower is better.")
d.metric("Calinski-Harabasz", f"{scores['calinski_harabasz']:,.0f}", help="Higher is better.")
for col, (cluster, row) in zip(st.columns(len(clusters)), clusters.iterrows()):
    name, description = config.CLUSTER_DESCRIPTIONS[cluster]
    with col.container(border=True):
        st.markdown(f"**{cluster}: {name}**")
        st.markdown(f"{row['share %']:.0f}% of bookings")
        st.write(description)

st.header("Saved artifacts")
if st.button("Load artifacts", type="primary"):
    clear_caches()
    loaded = []
    for path in [config.deployed_classifier(), config.deployed_regressor(), config.deployed_clusterer()]:
        model = load_model(path)
        loaded.append(f"{path.relative_to(config.ROOT).as_posix()}: {type(model).__name__}")
    st.success("Loaded " + ", ".join(loaded))
table = artifact_table()

missing = table[~table["Found"]]
if len(missing):
    st.error(f"{len(missing)} artifact(s) missing. Run `python main.py collect-pretrained` (notebook models) or retrain on the Train page.")
st.dataframe(table, hide_index=True, width="stretch")
