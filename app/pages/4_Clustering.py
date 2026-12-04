import pandas as pd
import streamlit as st
from sklearn.metrics import davies_bouldin_score, silhouette_score

import config
from utils import load_csv, load_model, show_figures

st.title("Clustering")

algo = st.radio("Algorithm", config.CLU_ALGOS, horizontal=True)
folder = config.ROOT / "Clustering" / algo
X = load_csv(config.CLU_DATA)


def model_input(model):
    for pca_path in folder.glob("model/*pca*.joblib"):
        pca = load_model(pca_path)
        if pca.n_components_ == model.n_features_in_:
            return pca.transform(X)
    return X.values


@st.cache_data
def evaluate(algo, version):
    model = load_model(folder / f"model/{algo}_{version}.joblib")
    Z = model_input(model)
    labels = model.labels_ if hasattr(model, "labels_") else model.predict(Z)
    keep = labels != -1  # drop DBSCAN/HDBSCAN noise
    n = min(10_000, keep.sum())
    scores = {
        "clusters": len(set(labels[keep])),
        "noise %": round(100 * (1 - keep.mean()), 1),
        "silhouette (10k sample)": round(silhouette_score(Z[keep], labels[keep], sample_size=n, random_state=42), 3),
        "Davies-Bouldin": round(davies_bouldin_score(Z[keep], labels[keep]), 3),
    }
    return scores, pd.Series(labels).value_counts().sort_index()


st.subheader("Baseline vs tuned")
with st.spinner("Scoring saved models..."):
    results = {v: evaluate(algo, v) for v in ["baseline", "tuned"]}
st.dataframe(pd.DataFrame({v: r[0] for v, r in results.items()}).T.astype({"clusters": int}))

if results["tuned"][0]["clusters"] <= 20:
    st.write("Tuned cluster sizes (-1 = noise)")
    sizes = results["tuned"][1]
    sizes.index = sizes.index.astype(str)
    st.bar_chart(sizes)

st.subheader("Figures (tuned)")
show_figures(folder / "figs/tuned")
