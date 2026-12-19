import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import davies_bouldin_score, silhouette_score

import config
from utils import load_csv, load_model, show_figures

st.set_page_config(page_title="Clustering", layout="wide")
st.title("Clustering")
st.write("Unsupervised booking segments. The models only see the scaled clustering features below; "
         "IsCanceled is never an input and is shown afterwards only to describe the clusters.")

algo = st.radio("Algorithm", config.CLU_ALGOS, horizontal=True, format_func=config.CLU_NAMES.get)
fig_root = config.clu_dir("figures", algo)      # <fig_root>/baseline, <fig_root>/tuned
models = config.clu_dir("models", algo)          # main.py run if there is one, else the pretrained notebook models
source = "trained with main.py" if config.clu_trained_by_script(algo) else "pretrained (notebooks)"
st.caption(f"Models: {source}, `{models.relative_to(config.ROOT).as_posix()}`")
X = load_csv(config.CLU_DATA)


def model_input(model):
    """GMM / DBSCAN / HDBSCAN were fitted on a PCA projection saved next to them."""
    for pca_path in models.glob("*pca*.joblib"):
        pca = load_model(pca_path)
        if pca.n_components_ == model.n_features_in_:
            return pca.transform(X.values)   # PCA was fitted on a plain array
    return X.values


@st.cache_data
def full_labels(algo, version, source):   # source is part of the cache key: new models after training
    """Cluster of every booking. Agglomerative was fitted on a 10k sample and extended with a nearest-centroid assigner."""
    if algo == "agglo":
        return load_model(models / f"agglo_{version}_assigner.joblib").predict(X.values)
    model = load_model(models / f"{algo}_{version}.joblib")
    return model.labels_ if hasattr(model, "labels_") else model.predict(model_input(model))


@st.cache_data
def evaluate(algo, version, source):
    model = load_model(models / f"{algo}_{version}.joblib")
    if algo == "agglo":   # score on the sample it was fitted on
        idx = np.load(models / "agglo_sample_idx.npy")
        Z, labels = X.values[idx], model.labels_
    else:
        Z, labels = model_input(model), full_labels(algo, version, source)
    keep = labels != -1   # DBSCAN / HDBSCAN noise
    n_clusters = len(set(labels[keep]))
    scores = {"clusters": n_clusters, "noise %": round(100 * (1 - keep.mean()), 1),
              "silhouette (≤10k sample)": np.nan, "Davies-Bouldin": np.nan}
    if n_clusters >= 2:
        n = min(10_000, keep.sum())
        scores["silhouette (≤10k sample)"] = round(silhouette_score(Z[keep], labels[keep], sample_size=n, random_state=42), 3)
        scores["Davies-Bouldin"] = round(davies_bouldin_score(Z[keep], labels[keep]), 3)
    return scores


st.subheader("Baseline vs tuned")
with st.spinner("Scoring saved models..."):
    table = pd.DataFrame({v: evaluate(algo, v, source) for v in ["baseline", "tuned"]}).T
st.dataframe(table.astype({"clusters": int}), width="stretch")
st.caption("Silhouette: higher is better (−1 to 1). Davies–Bouldin: lower is better. Noise points are excluded.")

st.subheader("Cluster profiles (tuned, original units)")
labels = full_labels(algo, "tuned", source)
n_clusters = len(set(labels) - {-1})
if n_clusters > 20:
    st.info(f"{n_clusters} clusters: too many for a profile table.")
else:
    raw = load_csv(config.CLU_PROFILE_DATA)
    profile = raw.assign(Cluster=labels).groupby("Cluster").agg(
        Bookings=("LeadTime", "size"),
        LeadTime=("LeadTime", "median"),
        ADR=("ADR", "median"),
        Nights=("TotalNights", "median"),
        Guests=("TotalGuests", "mean"),
        SpecialRequests=("TotalOfSpecialRequests", "mean"),
        RepeatedGuest=("IsRepeatedGuest", "mean"),
        TopSegment=("MarketSegment", lambda s: s.value_counts().index[0]),
        CancelRate=("IsCanceled", "mean"),
    )
    profile.insert(1, "Share", profile["Bookings"] / profile["Bookings"].sum())
    profile.index = profile.index.map(lambda c: "noise" if c == -1 else str(c))
    st.dataframe(profile, width="stretch", column_config={
        "Share": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1),
        "LeadTime": st.column_config.NumberColumn("Lead time (median days)", format="%.0f"),
        "ADR": st.column_config.NumberColumn("ADR (median €)", format="%.2f"),
        "Nights": st.column_config.NumberColumn("Nights (median)", format="%.0f"),
        "Guests": st.column_config.NumberColumn("Guests (mean)", format="%.2f"),
        "SpecialRequests": st.column_config.NumberColumn("Special requests (mean)", format="%.2f"),
        "RepeatedGuest": st.column_config.NumberColumn("Repeated guests", format="percent"),
        "CancelRate": st.column_config.NumberColumn("Cancel rate (not an input)", format="percent"),
    })

st.subheader("Figures")
versions = [p.name for p in sorted(fig_root.iterdir()) if p.is_dir() and any(p.glob("*.png"))] if fig_root.exists() else []
if versions:
    version = st.radio("Figures of", versions, index=len(versions) - 1, horizontal=True)
    show_figures(fig_root / version)
else:
    st.caption("No figures saved for this algorithm.")
