"""K-Means, converted cell by cell from Clustering/kmeans/kmeans.ipynb (baseline) and kmeans_tuned.ipynb.

- Baseline: sklearn defaults except k = 5 (not renumbered, as in the notebook).
- Search space: k = 2 to 12 x init k-means++ / random, one start each (n_init=1), fitted on all bookings.
- k = best mean rank of silhouette (higher is better) and Davies-Bouldin (lower is better).
- Final model: chosen k with init k-means++, clusters renumbered by size (C0 = largest), centroids reordered
  the same way so predict() on the saved model gives the same numbering.
"""
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_samples, silhouette_score

from src.clustering.common import (COLORS, RANDOM_STATE, STYLE, load_data, most_common, output_dirs, save,
                                   save_results, silhouette_sample)

NAME = "kmeans"
MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]


def evaluate(X, S, model):
    lab = model.labels_
    return {"silhouette": silhouette_score(X[S], lab[S]),
            "davies_bouldin": davies_bouldin_score(X, lab),
            "calinski_harabasz": calinski_harabasz_score(X, lab),
            "inertia": model.inertia_}


def plot_sizes_silhouette(X, S, labels, n_clusters, fig_dir, name):
    sil = silhouette_samples(X[S], labels[S])
    mean_sil, negative = [], []
    for k in range(n_clusters):
        mean_sil.append(sil[labels[S] == k].mean())
        negative.append((sil[labels[S] == k] < 0).mean() * 100)
    per_cluster = pd.DataFrame({
        "share %": np.bincount(labels) / len(X) * 100,
        "mean silhouette": mean_sil,
        "% negative silhouette": negative,
    }, index=[f"C{k}" for k in range(n_clusters)])

    axes = per_cluster.plot.bar(subplots=True, layout=(1, 3), figsize=(13, 3.5), legend=False, rot=0)
    for ax in axes.flat:
        fmt = "%.3f" if ax.get_title() == "mean silhouette" else "%.1f"
        ax.bar_label(ax.containers[0], fmt=fmt)     # value above each bar
        ax.margins(y=0.15)
    save(fig_dir, name)
    return per_cluster


def baseline_part(X, S, info, model_cols, fig_dir):
    """kmeans.ipynb: fit, scores, sizes / silhouette, profile, LeadTime vs ADR, PCA view."""
    start = time.perf_counter()
    km = KMeans(n_clusters=5, random_state=RANDOM_STATE).fit(X)
    fit_time = time.perf_counter() - start
    labels = km.labels_
    C = [f"C{k}" for k in range(km.n_clusters)]
    print(pd.DataFrame([evaluate(X, S, km)], index=["baseline (k=5)"]).round(3).to_string())

    plot_sizes_silhouette(X, S, labels, km.n_clusters, fig_dir, "01_sizes_silhouette.png")

    g = info.groupby(labels)
    prof = pd.DataFrame({
        "lead time (median days)": g["LeadTime"].median(),
        "nights (median)": g["TotalNights"].median(),
        "guests (mean)": g["TotalGuests"].mean(),
        "ADR (median)": g["ADR"].median(),
        "special requests (mean)": g["TotalOfSpecialRequests"].mean(),
        "repeat guests %": g["IsRepeatedGuest"].mean() * 100,
        "main segment": g["Segment"].agg(most_common),
    })
    prof.index = C
    print(prof.round(1).to_string())

    # LeadTime vs ADR (two original features) coloured by cluster, on the 10k sample
    plt.figure(figsize=(9.5, 5.4))
    for k in range(km.n_clusters):
        m = labels[S] == k
        plt.scatter(info["LeadTime"].values[S][m], info["ADR"].values[S][m], s=5, alpha=0.5, color=COLORS[k],
                    label=f"C{k}")
    plt.xscale("symlog", linthresh=1)   # log scale that can still show LeadTime = 0
    plt.xlabel("LeadTime (days, log scale)")
    plt.ylabel("ADR (€)")
    plt.title("Baseline clusters on LeadTime vs ADR")
    plt.legend(markerscale=3)
    save(fig_dir, "02_leadtime_adr_scatter.png")

    pca = PCA(n_components=2).fit(X)
    P = pca.transform(X[S])
    print("variance explained by PC1 + PC2:", round(pca.explained_variance_ratio_.sum(), 3))
    plt.figure(figsize=(9, 6))
    for k in range(km.n_clusters):
        points = P[labels[S] == k]
        plt.scatter(points[:, 0], points[:, 1], s=4, alpha=0.4, color=COLORS[k], label=f"C{k}")
    centers = pca.transform(km.cluster_centers_)
    plt.scatter(centers[:, 0], centers[:, 1], marker="X", s=150, color="black")
    plt.xlabel("PC1")
    plt.ylabel("PC2")
    plt.title("Baseline K-Means clusters in PCA space (X = centroid)")
    plt.legend(markerscale=2)
    save(fig_dir, "03_pca_clusters.png")
    print(pd.DataFrame(pca.components_.T, index=model_cols, columns=["PC1", "PC2"]).round(2).to_string())
    return km, fit_time


def train():
    plt.rcParams.update(STYLE)
    results_dir, model_dir, base_figs, tuned_figs = output_dirs(NAME)
    X, info, model_cols = load_data()
    S = silhouette_sample(len(X))

    # ---- kmeans.ipynb ----
    baseline, baseline_time = baseline_part(X, S, info, model_cols, base_figs)

    # ---- kmeans_tuned.ipynb ----
    baseline_scores = evaluate(X, S, baseline)

    # 4 grid search over k and init
    rows = []
    search_start = time.perf_counter()
    for k in range(2, 13):
        for init in ["k-means++", "random"]:
            model = KMeans(n_clusters=k, init=init, n_init=1, random_state=RANDOM_STATE).fit(X)
            rows.append({"k": k, "init": init, **evaluate(X, S, model)})
    search_time = time.perf_counter() - search_start
    res = pd.DataFrame(rows)
    print(res.pivot(index="k", columns="init", values=["silhouette", "davies_bouldin"]).round(3).to_string())

    # 5 choosing k: best average rank of silhouette (higher is better) and Davies-Bouldin (lower is better)
    res["mean_rank"] = (res["silhouette"].rank(ascending=False) + res["davies_bouldin"].rank()) / 2
    BEST_K = int(res.loc[res["mean_rank"].idxmin(), "k"])
    print("best k:", BEST_K)

    fig, axes = plt.subplots(2, 2, figsize=(12, 7))
    for ax, metric in zip(axes.flat, ["inertia", "silhouette", "davies_bouldin", "calinski_harabasz"]):
        res.pivot(index="k", columns="init", values=metric).plot(ax=ax, marker="o", title=metric)
        ax.axvline(BEST_K, color="red", ls="--")
    save(tuned_figs, "01_k_selection.png")

    # 6 baseline vs tuned: refit, renumber the clusters by size (C0 = largest), reorder the centroids the same way
    start = time.perf_counter()
    final = KMeans(n_clusters=BEST_K, init="k-means++", n_init=1, random_state=RANDOM_STATE).fit(X)
    tuned_time = time.perf_counter() - start
    order = np.argsort(-np.bincount(final.labels_))            # old cluster ids, largest first
    new_id = {}
    for new, old in enumerate(order):
        new_id[old] = new
    new_labels = []
    for old in final.labels_:
        new_labels.append(new_id[old])
    final.labels_ = np.array(new_labels)
    final.cluster_centers_ = final.cluster_centers_[order]
    labels = final.labels_
    C = [f"C{k}" for k in range(BEST_K)]

    tuned_scores = evaluate(X, S, final)
    comparison = pd.DataFrame([baseline_scores, tuned_scores], index=["baseline", "tuned"])
    comparison.loc["change"] = comparison.loc["tuned"] - comparison.loc["baseline"]
    axes = comparison.loc[["baseline", "tuned"], ["silhouette", "davies_bouldin", "calinski_harabasz"]].plot.bar(
        subplots=True, layout=(1, 3), figsize=(12, 3.5), legend=False, rot=0)
    for ax in axes.flat:
        fmt = "%.0f" if ax.get_title() == "calinski_harabasz" else "%.3f"
        ax.bar_label(ax.containers[0], fmt=fmt)
        ax.margins(y=0.15)
    save(tuned_figs, "02_baseline_vs_tuned.png")

    # 7 tuned clusters
    plot_sizes_silhouette(X, S, labels, BEST_K, tuned_figs, "03_sizes_silhouette.png")

    g = info.groupby(labels)
    prof = pd.DataFrame({
        "lead time (median days)": g["LeadTime"].median(),
        "nights (median)": g["TotalNights"].median(),
        "guests (mean)": g["TotalGuests"].mean(),
        "ADR (median)": g["ADR"].median(),
        "special requests (mean)": g["TotalOfSpecialRequests"].mean(),
        "repeat guests %": g["IsRepeatedGuest"].mean() * 100,
    })
    prof.index = C
    print(prof.round(1).to_string())

    mix = pd.crosstab(labels, info["Segment"], normalize="index") * 100
    mix.index = C
    mix.plot.barh(stacked=True, figsize=(10, 3.5), title="Segment mix (% of each cluster)")
    plt.gca().invert_yaxis()
    plt.legend(bbox_to_anchor=(1, 1))
    save(tuned_figs, "04_segment_mix.png")

    # PCA
    pca = PCA(n_components=2).fit(X)
    P = pca.transform(X[S])
    print("variance explained by PC1 + PC2:", round(pca.explained_variance_ratio_.sum(), 3))
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), sharex=True, sharey=True)
    for ax, model, title in [(axes[0], baseline, "Baseline (k = 5)"), (axes[1], final, f"Tuned (k = {BEST_K})")]:
        for k in range(model.n_clusters):
            points = P[model.labels_[S] == k]
            ax.scatter(points[:, 0], points[:, 1], s=4, alpha=0.4, color=COLORS[k], label=f"C{k}")
        centers = pca.transform(model.cluster_centers_)
        ax.scatter(centers[:, 0], centers[:, 1], marker="X", s=150, color="black", label="centroid")
        ax.set_title(title)
        ax.set_xlabel("PC1")
        ax.legend(markerscale=2)
    axes[0].set_ylabel("PC2")
    save(tuned_figs, "05_pca_baseline_vs_tuned.png")

    # 8 how the clusters differ from the average booking: (cluster mean - overall mean) / overall std
    desc = info.copy()
    desc["HasChildren"] = ((desc["Children"] + desc["Babies"]) > 0).astype(int)
    feats = desc[["LeadTime", "TotalNights", "TotalGuests", "ADR", "TotalOfSpecialRequests", "IsRepeatedGuest",
                  "HasChildren"]]
    effect = (feats.groupby(labels).mean() - feats.mean()) / feats.std()
    effect.index = C
    ax = effect.T.plot.barh(figsize=(10, 8), title="Effect size per feature")
    for bars in ax.containers:
        ax.bar_label(bars, fmt="%+.2f", fontsize=7, padding=2)   # value at the end of each bar
    ax.margins(x=0.1)                                            # room for the labels
    plt.axvline(0, color="black", lw=0.8)
    plt.gca().invert_yaxis()
    save(tuned_figs, "06_effect_sizes.png")

    season = pd.crosstab(desc["ArrivalDateMonth"], labels, normalize="columns").reindex(MONTHS) * 100
    season.columns = C
    season.index = [m[:3] for m in MONTHS]
    season.plot(figsize=(11, 4), marker="o", title="Arrival month per cluster (% of the cluster's bookings)")
    plt.xticks(range(12), season.index)
    save(tuned_figs, "07_season_per_cluster.png")

    # 9 leakage audit: IsCanceled was not an input and not used to pick any hyperparameter
    rate = info.groupby(labels)["IsCanceled"].mean() * 100
    rate.index = C
    overall = info["IsCanceled"].mean() * 100
    ax = rate.plot.bar(figsize=(7, 3.5), rot=0, color=COLORS[:BEST_K], title="Cancellation rate per cluster (%)")
    ax.bar_label(ax.containers[0], fmt="%.1f")
    ax.axhline(overall, color="black", ls="--", lw=0.8, label=f"all bookings ({overall:.1f}%)")
    ax.set_ylim(0, 100)
    ax.legend(handles=ax.lines)
    save(tuned_figs, "08_cancellation.png")
    print(f"cancellation per cluster: {rate.round(1).to_dict()} (all bookings {overall:.1f}%)")

    # save the tuned model (+ results and training times, required by the spec)
    comparison["fit time (s)"] = [baseline_time, tuned_time, tuned_time - baseline_time]
    save_results(NAME, results_dir, model_dir, comparison, res, {
        "baseline": {"n_clusters": 5, "other": "sklearn defaults"},
        "search_space": {"k": list(range(2, 13)), "init": ["k-means++", "random"], "n_init": 1},
        "best": {"n_clusters": BEST_K, "init": "k-means++", "n_init": 1},
        "search time (s)": search_time,
    }, {"kmeans_baseline.joblib": baseline, "kmeans_tuned.joblib": final})
