"""Agglomerative clustering, converted cell by cell from Clustering/agglo/agglo.ipynb (baseline) and agglo_tuned.ipynb.

- Fitted on the fixed 10k sample: the full distance matrix of 78,935 bookings (~25 GB) does not fit in memory.
  Every score is computed on that sample.
- AgglomerativeClustering has no predict(): a NearestCentroid fitted on the sample labels assigns every other
  booking (and new ones in the app). The tree, the assigner and the sample indices are saved together.
- Baseline: sklearn defaults (ward, euclidean) except k = 5, clusters renumbered by size.
- Search space: ward / euclidean, and complete / average / single x euclidean / manhattan / cosine; k = 2 to 12.
  The tree of one linkage + metric does not depend on k, so it is built once (cached) and cut at every k.
  The notebook caches in cache_agglo/; here the cache is a temporary folder deleted after the search
  (same trees, nothing left on disk).
- Valid: k >= 3 and smallest cluster >= 5%; best mean rank of silhouette and Davies-Bouldin.
"""
import shutil
import tempfile
import time

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.metrics import (adjusted_rand_score, calinski_harabasz_score, davies_bouldin_score, silhouette_samples,
                             silhouette_score)
from sklearn.neighbors import NearestCentroid

from src.clustering.common import RANDOM_STATE, load_data, most_common, output_dirs, save, save_results, \
    silhouette_sample

NAME = "agglo"

# the agglomerative notebooks use their own palette
deepgreen = "#1d6c61"
verdigris = "#3e89ab"
red = "#c4515a"
COLORS = [deepgreen, verdigris, "#d08c3a", "#8a5aa3", "#5aa371", red,
          "#8cc3dd", "#a8d5b4", "#1f4e66", "#4fb3a3", "#7a9c8f", "#c9dcd5"]
STYLE = {"axes.grid": True, "grid.color": "#e6eeeb", "axes.axisbelow": True,
         "axes.spines.top": False, "axes.spines.right": False,
         "axes.prop_cycle": plt.cycler(color=COLORS)}


def evaluate(XS, labels_s):
    """labels_s = labels of the 10k sample. Every metric is computed on the sample."""
    sizes = np.bincount(labels_s)
    return {"clusters": len(sizes),
            "smallest cluster %": sizes.min() / len(labels_s) * 100,
            "silhouette": silhouette_score(XS, labels_s),
            "davies_bouldin": davies_bouldin_score(XS, labels_s),
            "calinski_harabasz": calinski_harabasz_score(XS, labels_s)}


def plot_dendrogram(Z, labels_s, cut, cut_label, ylabel, title, fig_dir, name, xlabel=None):
    """Last 30 merges, every branch coloured with its cluster's colour (grey where two clusters meet)."""
    n = len(labels_s)
    node = {}
    for i in range(n):
        node[i] = labels_s[i]                                 # cluster of every leaf
    for j, (a, b, _, _) in enumerate(Z):                      # a merged node keeps the label if both children agree
        node[n + j] = node[int(a)] if node[int(a)] == node[int(b)] else -1

    def branch_color(i):
        if node[i] >= 0:
            return COLORS[node[i]]
        return "grey"

    plt.figure(figsize=(12, 4.5))
    dendrogram(Z, truncate_mode="lastp", p=30, leaf_font_size=8, link_color_func=branch_color)
    plt.axhline(cut, color=red, ls="--", label=cut_label)
    plt.ylabel(ylabel)
    if xlabel is not None:                                # only the baseline notebook labels the x-axis
        plt.xlabel(xlabel)
    plt.title(title)
    plt.legend()
    save(fig_dir, name)
    return node


def plot_sizes_silhouette(XS, labels_s, share, n_clusters, fig_dir, name):
    sil = silhouette_samples(XS, labels_s)
    mean_sil, negative = [], []
    for k in range(n_clusters):
        mean_sil.append(sil[labels_s == k].mean())
        negative.append((sil[labels_s == k] < 0).mean() * 100)
    per_cluster = pd.DataFrame({"share %": share, "mean silhouette": mean_sil, "% negative silhouette": negative},
                               index=[f"C{k}" for k in range(n_clusters)])
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.5))
    for ax, col in zip(axes, per_cluster.columns):       # one colour per cluster, same as every other plot
        bars = ax.bar(per_cluster.index, per_cluster[col], color=COLORS[:len(per_cluster)])
        ax.bar_label(bars, fmt="%.3f" if col == "mean silhouette" else "%.1f")
        ax.set_title(col)
        ax.margins(y=0.15)
    save(fig_dir, name)
    print(per_cluster.round(3).to_string())


def baseline_part(X, S, info, fig_dir):
    """agglo.ipynb: tree on the sample, nearest-centroid assigner, sizes / silhouette, dendrogram, profile, PCA."""
    XS = X[S]
    start = time.perf_counter()
    baseline = AgglomerativeClustering(n_clusters=5).fit(XS)
    fit_time = time.perf_counter() - start
    print(f"training time: {fit_time:.1f} s")

    # renumber the clusters by size so that C0 is the largest
    order = np.argsort(-np.bincount(baseline.labels_))
    new_id = np.empty_like(order)
    new_id[order] = np.arange(len(order))
    baseline.labels_ = new_id[baseline.labels_]
    labels_s = baseline.labels_
    print(pd.DataFrame([evaluate(XS, labels_s)], index=["Agglomerative baseline (ward, k=5)"]).round(3).to_string())

    # 4 assign every booking
    assigner = NearestCentroid().fit(XS, labels_s)
    labels = assigner.predict(X)                       # labels for all bookings
    print("sample bookings that keep their own label:", f"{(labels[S] == labels_s).mean():.1%}")
    sizes = np.bincount(labels)
    share = sizes / len(X) * 100

    # 5 cluster sizes and silhouette per cluster
    plot_sizes_silhouette(XS, labels_s, share, len(sizes), fig_dir, "01_sizes_silhouette.png")

    # 6 dendrogram (same tree as the baseline model)
    Z = linkage(XS, method="ward")
    cut = (Z[-5, 2] + Z[-4, 2]) / 2         # halfway between the merge that leaves 5 clusters and the next one
    for k in range(6, 0, -1):               # Z[-k] is the merge from k + 1 to k clusters
        print(f"{k + 1} -> {k} clusters: merge distance {Z[-k, 2]:.1f}")
    plot_dendrogram(Z, labels_s, cut, "cut for k = 5", "merge distance (Ward)",
                    "Dendrogram, last 30 merges (10k sample)", fig_dir, "02_dendrogram.png",
                    xlabel="cluster size (number in brackets)")

    # 7 what the clusters look like
    C = [f"C{k}" for k in range(len(sizes))]
    g = info.groupby(labels)
    prof = pd.DataFrame({
        "share %": share,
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

    # 8 PCA view
    pca = PCA(n_components=2, random_state=RANDOM_STATE).fit(X)
    P = pca.transform(XS)
    ev = pca.explained_variance_ratio_
    print("PC1 {:.1%}, PC2 {:.1%}, together {:.1%}".format(ev[0], ev[1], ev.sum()))
    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    for k in range(len(sizes)):
        m = labels_s == k
        ax.scatter(P[m, 0], P[m, 1], s=4, alpha=0.4, color=COLORS[k], label=f"C{k}")
    ax.set_xlabel(f"PC1 ({ev[0]:.0%})")
    ax.set_ylabel(f"PC2 ({ev[1]:.0%})")
    ax.set_title("Baseline agglomerative clusters in PCA space (10k sample)")
    ax.legend(markerscale=3)
    save(fig_dir, "03_pca_clusters.png")
    return baseline, assigner, fit_time


def train():
    plt.rcParams.update(STYLE)
    results_dir, model_dir, base_figs, tuned_figs = output_dirs(NAME)
    X, info, _ = load_data()
    S = silhouette_sample(len(X))   # the same fixed sample as the other notebooks
    XS = X[S]

    # ---- agglo.ipynb ----
    baseline, baseline_assigner, baseline_time = baseline_part(X, S, info, base_figs)

    # ---- agglo_tuned.ipynb ----
    baseline_scores = evaluate(XS, baseline.labels_)

    # 4 grid search over linkage, metric and k (the tree is built once per linkage + metric and cut at every k)
    configs = [("ward", "euclidean")]
    for link in ["complete", "average", "single"]:
        for metric in ["euclidean", "manhattan", "cosine"]:
            configs.append((link, metric))
    cache_dir = tempfile.mkdtemp(prefix="cache_agglo_")
    CACHE = joblib.Memory(cache_dir, verbose=0)
    rows = []
    tree_time = {}
    search_start = time.perf_counter()
    try:
        for link, metric in configs:
            tree_time[f"{link} / {metric}"] = 0.0
            for k in range(2, 13):
                start = time.perf_counter()
                model = AgglomerativeClustering(n_clusters=k, linkage=link, metric=metric,
                                                memory=CACHE, compute_full_tree=True).fit(XS)
                tree_time[f"{link} / {metric}"] += time.perf_counter() - start   # the other k reuse the tree
                rows.append({"linkage": link, "metric": metric, "k": k, **evaluate(XS, model.labels_)})
    finally:
        shutil.rmtree(cache_dir, ignore_errors=True)
    search_time = time.perf_counter() - search_start
    res = pd.DataFrame(rows)
    res["valid"] = (res["smallest cluster %"] >= 5) & (res["k"] >= 3)
    print("valid configurations:", res["valid"].sum(), "of", len(res))
    print(pd.Series(tree_time, name="fit time for all k (s)").round(1).to_string())

    # 5 choosing the configuration
    valid = res[res["valid"]].drop(columns="valid").copy()
    valid["mean_rank"] = (valid["silhouette"].rank(ascending=False) + valid["davies_bouldin"].rank()) / 2
    best = valid.loc[valid["mean_rank"].idxmin()]
    BEST_LINKAGE, BEST_METRIC, BEST_K = best["linkage"], best["metric"], int(best["k"])
    print("best:", BEST_LINKAGE, BEST_METRIC, "k =", BEST_K)
    print(valid.sort_values("mean_rank").head(10).round(3).to_string())

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, metric in zip(axes, ["silhouette", "davies_bouldin", "calinski_harabasz"]):
        for (link, m), grp in valid.groupby(["linkage", "metric"]):
            ax.plot(grp["k"], grp[metric], marker="o", ms=3, label=f"{link} / {m}")
        ax.axvline(BEST_K, color=red, ls="--")
        ax.set_title(metric)
        ax.set_xlabel("k")
    axes[0].legend(fontsize=7)
    save(tuned_figs, "01_k_selection.png")

    # dendrogram of the chosen linkage, branches coloured by the final clusters
    Z = linkage(XS, method=BEST_LINKAGE, metric="cityblock" if BEST_METRIC == "manhattan" else BEST_METRIC)
    cut = (Z[-BEST_K, 2] + Z[-BEST_K + 1, 2]) / 2
    for k in range(BEST_K + 2, 1, -1):               # Z[-k] is the merge from k + 1 to k clusters
        print(f"{k + 1} -> {k} clusters: merge distance {Z[-k, 2]:.3f}")
    lab = AgglomerativeClustering(n_clusters=BEST_K, linkage=BEST_LINKAGE, metric=BEST_METRIC).fit(XS).labels_
    order = np.argsort(-np.bincount(lab))
    new_id = np.empty_like(order)
    new_id[order] = np.arange(len(order))
    lab = new_id[lab]
    node = plot_dendrogram(Z, lab, cut, f"cut for k = {BEST_K}", "merge distance",
                           f"Dendrogram, last 30 merges ({BEST_LINKAGE} / {BEST_METRIC})", tuned_figs,
                           "02_dendrogram.png")
    mixed = 0
    for j in range(len(XS) - BEST_K):
        if node[len(XS) + j] == -1:
            mixed += 1
    print("branches below the cut that mix two clusters:", mixed)   # should be 0

    # 6 is a 10k sample enough? the tuned configuration on two other samples, compared with the adjusted Rand index
    runs = []
    for seed in [RANDOM_STATE, 1, 2]:
        idx = np.sort(np.random.default_rng(seed).choice(len(X), size=10_000, replace=False))
        run_labels = AgglomerativeClustering(n_clusters=BEST_K, linkage=BEST_LINKAGE,
                                             metric=BEST_METRIC).fit(X[idx]).labels_
        runs.append(NearestCentroid().fit(X[idx], run_labels).predict(X))
    ari = []
    for a in runs:
        row = []
        for b in runs:
            row.append(adjusted_rand_score(a, b))
        ari.append(row)
    print(pd.DataFrame(ari, index=["seed 42", "seed 1", "seed 2"],
                       columns=["seed 42", "seed 1", "seed 2"]).round(3).to_string())

    # 7 baseline vs tuned: refit, renumber by size (C0 = largest), nearest centroid for every booking
    start = time.perf_counter()
    final = AgglomerativeClustering(n_clusters=BEST_K, linkage=BEST_LINKAGE, metric=BEST_METRIC).fit(XS)
    tuned_time = time.perf_counter() - start
    print(f"training time: {tuned_time:.1f} s")
    order = np.argsort(-np.bincount(final.labels_))
    new_id = {}
    for new, old in enumerate(order):
        new_id[old] = new
    new_labels = []
    for old in final.labels_:
        new_labels.append(new_id[old])
    final.labels_ = np.array(new_labels)
    labels_s = final.labels_

    assigner = NearestCentroid().fit(XS, labels_s)
    labels = assigner.predict(X)
    print("sample bookings that keep their own label:", f"{(labels[S] == labels_s).mean():.1%}")
    C = [f"C{k}" for k in range(BEST_K)]

    tuned_scores = evaluate(XS, labels_s)
    comparison = pd.DataFrame([baseline_scores, tuned_scores], index=["baseline", "tuned"])
    comparison.loc["change"] = comparison.loc["tuned"] - comparison.loc["baseline"]
    axes = comparison.loc[["baseline", "tuned"], ["silhouette", "davies_bouldin", "calinski_harabasz"]].plot.bar(
        subplots=True, layout=(1, 3), figsize=(12, 3.5), legend=False, rot=0)
    for ax in axes.flat:
        fmt = "%.0f" if ax.get_title() == "calinski_harabasz" else "%.3f"
        ax.bar_label(ax.containers[0], fmt=fmt)
        ax.margins(y=0.15)
    save(tuned_figs, "03_baseline_vs_tuned.png")

    # 8 tuned clusters
    plot_sizes_silhouette(XS, labels_s, np.bincount(labels) / len(X) * 100, BEST_K, tuned_figs,
                          "04_sizes_silhouette.png")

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
    save(tuned_figs, "05_segment_mix.png")

    # PCA view
    pca = PCA(n_components=2, random_state=RANDOM_STATE).fit(X)
    P = pca.transform(XS)
    print("variance explained by PC1 + PC2:", round(pca.explained_variance_ratio_.sum(), 3))
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), sharex=True, sharey=True)
    for ax, lab, title in [(axes[0], baseline.labels_, "Baseline (ward, k = 5)"),
                           (axes[1], labels_s, f"Tuned ({BEST_LINKAGE}, k = {BEST_K})")]:
        for k in np.unique(lab):
            points = P[lab == k]
            ax.scatter(points[:, 0], points[:, 1], s=4, alpha=0.4, color=COLORS[k], label=f"C{k}")
        ax.set_title(title)
        ax.set_xlabel("PC1")
        ax.legend(markerscale=2)
    axes[0].set_ylabel("PC2")
    save(tuned_figs, "06_pca_baseline_vs_tuned.png")

    # 9 how the clusters differ from the average booking
    desc = info.copy()
    desc["HasChildren"] = ((desc["Children"] + desc["Babies"]) > 0).astype(int)
    feats = desc[["LeadTime", "TotalNights", "TotalGuests", "ADR", "TotalOfSpecialRequests", "IsRepeatedGuest",
                  "HasChildren"]]
    effect = (feats.groupby(labels).mean() - feats.mean()) / feats.std()
    effect.index = C
    ax = effect.T.plot.barh(figsize=(10, 8), title="Effect size per feature")
    for bars in ax.containers:
        ax.bar_label(bars, fmt="%+.2f", fontsize=7, padding=2)
    ax.margins(x=0.1)
    plt.axvline(0, color="black", lw=0.8)
    plt.gca().invert_yaxis()
    save(tuned_figs, "07_effect_sizes.png")

    # 10 leakage audit: IsCanceled was not an input and not used to choose any hyperparameter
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

    # save the tree, the assigner and the sample (+ results and training times, required by the spec)
    comparison["fit time (s)"] = [baseline_time, tuned_time, tuned_time - baseline_time]
    save_results(NAME, results_dir, model_dir, comparison, res, {
        "fitted on": "the fixed 10k sample; NearestCentroid assigns every other booking",
        "baseline": {"n_clusters": 5, "linkage": "ward", "metric": "euclidean"},
        "search_space": {"linkage / metric": [f"{link} / {metric}" for link, metric in configs],
                         "k": list(range(2, 13))},
        "valid": "k >= 3 and smallest cluster >= 5% of the sample",
        "best": {"n_clusters": BEST_K, "linkage": BEST_LINKAGE, "metric": BEST_METRIC},
        "search time (s)": search_time,
    }, {"agglo_sample_idx.npy": S,
        "agglo_baseline.joblib": baseline, "agglo_baseline_assigner.joblib": baseline_assigner,
        "agglo_tuned_assigner.joblib": assigner, "agglo_tuned.joblib": final})
