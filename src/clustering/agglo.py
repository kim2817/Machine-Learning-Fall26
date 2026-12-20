"""Agglomerative clustering, converted from Clustering/agglo/agglo.ipynb (baseline) and agglo_tuned.ipynb (tuned).

Why a sample: the full distance matrix of 78,935 bookings (~25 GB) does not fit in memory, so every tree is
built on the fixed 10k sample and every score is computed on that sample. AgglomerativeClustering has no
predict(), so a NearestCentroid fitted on the sample labels assigns every other booking (and new ones in the app).

Names used everywhere in this file:
    X         all bookings, 12 scaled model columns          labels    cluster of every booking (from the assigner)
    S         indices of the fixed 10k sample                 labels_s  cluster of every sample booking (from the tree)
    XS        X[S], the sample the trees are fitted on        info      raw columns, only to describe the clusters

Steps (train() at the bottom runs them in this order):
    agglo.ipynb        fit_baseline -> plot_baseline -> describe_baseline
    agglo_tuned.ipynb  grid_search -> choose_config -> check_dendrogram -> stability_check -> fit_tuned
                       -> plot_comparison -> describe_tuned -> leakage_audit -> save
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

# the agglomerative notebooks use their own palette: cluster Ck is always drawn in COLORS[k]
deepgreen = "#1d6c61"
verdigris = "#3e89ab"
red = "#c4515a"
COLORS = [deepgreen, verdigris, "#d08c3a", "#8a5aa3", "#5aa371", red,
          "#8cc3dd", "#a8d5b4", "#1f4e66", "#4fb3a3", "#7a9c8f", "#c9dcd5"]
STYLE = {"axes.grid": True, "grid.color": "#e6eeeb", "axes.axisbelow": True,
         "axes.spines.top": False, "axes.spines.right": False,
         "axes.prop_cycle": plt.cycler(color=COLORS)}

# search space (agglo_tuned.ipynb section 3)
LINKAGES = ["complete", "average", "single"]       # ward only works with euclidean, so it is added on its own
METRICS = ["euclidean", "manhattan", "cosine"]
K_VALUES = range(2, 13)
MIN_K = 3                                          # valid configuration: k >= 3 ...
MIN_SHARE = 5                                      # ... and smallest cluster >= 5% of the sample


# ---------------------------------------------------------------- small helpers

def evaluate(XS, labels_s):
    """Scores of one clustering of the sample (every metric is computed on the 10k sample)."""
    sizes = np.bincount(labels_s)
    return {"clusters": len(sizes),
            "smallest cluster %": sizes.min() / len(labels_s) * 100,
            "silhouette": silhouette_score(XS, labels_s),
            "davies_bouldin": davies_bouldin_score(XS, labels_s),
            "calinski_harabasz": calinski_harabasz_score(XS, labels_s)}


def renumber_by_size(labels_s):
    """Rename the clusters so that C0 is the largest, C1 the next one, and so on."""
    order = np.argsort(-np.bincount(labels_s))     # old cluster ids, largest cluster first
    new_id = np.empty_like(order)
    new_id[order] = np.arange(len(order))          # new_id[old id] = its place in that order
    return new_id[labels_s]


def assign_all(X, XS, labels_s, S):
    """NearestCentroid on the sample labels, then a label for every booking."""
    assigner = NearestCentroid().fit(XS, labels_s)
    labels = assigner.predict(X)
    print("sample bookings that keep their own label:", f"{(labels[S] == labels_s).mean():.1%}")
    return assigner, labels


def cluster_names(n_clusters):
    names = []
    for k in range(n_clusters):
        names.append(f"C{k}")
    return names


def plot_sizes_silhouette(XS, labels_s, share, fig_dir, name):
    """Share of bookings, mean silhouette and % negative silhouette of every cluster."""
    sil = silhouette_samples(XS, labels_s)
    n_clusters = len(share)
    mean_sil, negative = [], []
    for k in range(n_clusters):
        mean_sil.append(sil[labels_s == k].mean())
        negative.append((sil[labels_s == k] < 0).mean() * 100)
    per_cluster = pd.DataFrame({"share %": share, "mean silhouette": mean_sil, "% negative silhouette": negative},
                               index=cluster_names(n_clusters))
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.5))
    for ax, col in zip(axes, per_cluster.columns):
        bars = ax.bar(per_cluster.index, per_cluster[col], color=COLORS[:n_clusters])
        ax.bar_label(bars, fmt="%.3f" if col == "mean silhouette" else "%.1f")
        ax.set_title(col)
        ax.margins(y=0.15)
    save(fig_dir, name)
    print(per_cluster.round(3).to_string())


def plot_dendrogram(Z, labels_s, cut, cut_label, ylabel, title, fig_dir, name, xlabel=None):
    """Last 30 merges of the tree Z. A branch gets its cluster's colour, grey where two clusters meet.
    Returns node: node id -> cluster (or -1 for a mixed branch)."""
    n = len(labels_s)
    node = {}
    for i in range(n):                                    # nodes 0 .. n-1 are the sample bookings
        node[i] = labels_s[i]
    for j, (a, b, _, _) in enumerate(Z):                  # node n + j is the j-th merge, of children a and b
        if node[int(a)] == node[int(b)]:
            node[n + j] = node[int(a)]
        else:
            node[n + j] = -1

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


# ---------------------------------------------------------------- agglo.ipynb (baseline)

def fit_baseline(X, XS, S):
    """Sections 3-4: sklearn defaults (ward, euclidean) except k = 5, then assign every booking."""
    start = time.perf_counter()
    baseline = AgglomerativeClustering(n_clusters=5).fit(XS)
    fit_time = time.perf_counter() - start
    print(f"training time: {fit_time:.1f} s")
    baseline.labels_ = renumber_by_size(baseline.labels_)
    scores = evaluate(XS, baseline.labels_)
    print(pd.DataFrame([scores], index=["Agglomerative baseline (ward, k=5)"]).round(3).to_string())
    assigner, labels = assign_all(X, XS, baseline.labels_, S)
    return baseline, assigner, labels, scores, fit_time


def plot_baseline(X, XS, labels_s, labels, fig_dir):
    """Sections 5, 6 and 8: sizes / silhouette, dendrogram, PCA view."""
    share = np.bincount(labels) / len(X) * 100
    plot_sizes_silhouette(XS, labels_s, share, fig_dir, "01_sizes_silhouette.png")

    # dendrogram: the same ward tree as the baseline model, cut halfway between the merges at 5 and 4 clusters
    Z = linkage(XS, method="ward")
    cut = (Z[-5, 2] + Z[-4, 2]) / 2
    for k in range(6, 0, -1):                             # Z[-k] is the merge from k + 1 to k clusters
        print(f"{k + 1} -> {k} clusters: merge distance {Z[-k, 2]:.1f}")
    plot_dendrogram(Z, labels_s, cut, "cut for k = 5", "merge distance (Ward)",
                    "Dendrogram, last 30 merges (10k sample)", fig_dir, "02_dendrogram.png",
                    xlabel="cluster size (number in brackets)")

    # PCA view: fitted on all bookings, only the sample is drawn
    pca = PCA(n_components=2, random_state=RANDOM_STATE).fit(X)
    P = pca.transform(XS)
    ev = pca.explained_variance_ratio_
    print("PC1 {:.1%}, PC2 {:.1%}, together {:.1%}".format(ev[0], ev[1], ev.sum()))
    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    for k in range(len(share)):
        m = labels_s == k
        ax.scatter(P[m, 0], P[m, 1], s=4, alpha=0.4, color=COLORS[k], label=f"C{k}")
    ax.set_xlabel(f"PC1 ({ev[0]:.0%})")
    ax.set_ylabel(f"PC2 ({ev[1]:.0%})")
    ax.set_title("Baseline agglomerative clusters in PCA space (10k sample)")
    ax.legend(markerscale=3)
    save(fig_dir, "03_pca_clusters.png")


def describe_baseline(X, info, labels):
    """Section 7: what the clusters look like, in raw units."""
    g = info.groupby(labels)
    prof = pd.DataFrame({
        "share %": np.bincount(labels) / len(X) * 100,
        "lead time (median days)": g["LeadTime"].median(),
        "nights (median)": g["TotalNights"].median(),
        "guests (mean)": g["TotalGuests"].mean(),
        "ADR (median)": g["ADR"].median(),
        "special requests (mean)": g["TotalOfSpecialRequests"].mean(),
        "repeat guests %": g["IsRepeatedGuest"].mean() * 100,
        "main segment": g["Segment"].agg(most_common),
    })
    prof.index = cluster_names(len(prof))
    print(prof.round(1).to_string())


# ---------------------------------------------------------------- agglo_tuned.ipynb (tuned)

def search_configs():
    """Every linkage / metric pair of the search space."""
    configs = [("ward", "euclidean")]
    for link in LINKAGES:
        for metric in METRICS:
            configs.append((link, metric))
    return configs


def grid_search(XS):
    """Section 4: every linkage / metric pair, cut at every k.
    The tree of one pair does not depend on k, so joblib.Memory builds it once and the other k reuse it.
    The notebook caches in cache_agglo/; here the cache is a temporary folder deleted afterwards (same trees)."""
    cache_dir = tempfile.mkdtemp(prefix="cache_agglo_")
    cache = joblib.Memory(cache_dir, verbose=0)
    rows = []
    tree_time = {}
    search_start = time.perf_counter()
    try:
        for link, metric in search_configs():
            tree_time[f"{link} / {metric}"] = 0.0
            for k in K_VALUES:
                start = time.perf_counter()
                model = AgglomerativeClustering(n_clusters=k, linkage=link, metric=metric,
                                                memory=cache, compute_full_tree=True).fit(XS)
                tree_time[f"{link} / {metric}"] += time.perf_counter() - start
                row = {"linkage": link, "metric": metric, "k": k}
                row.update(evaluate(XS, model.labels_))
                rows.append(row)
    finally:
        shutil.rmtree(cache_dir, ignore_errors=True)
    search_time = time.perf_counter() - search_start

    res = pd.DataFrame(rows)
    res["valid"] = (res["smallest cluster %"] >= MIN_SHARE) & (res["k"] >= MIN_K)
    print("valid configurations:", res["valid"].sum(), "of", len(res))
    print(pd.Series(tree_time, name="fit time for all k (s)").round(1).to_string())
    return res, search_time


def choose_config(res, fig_dir):
    """Section 5: among the valid configurations, the best mean rank of silhouette (high) and Davies-Bouldin (low)."""
    valid = res[res["valid"]].drop(columns="valid").copy()
    valid["mean_rank"] = (valid["silhouette"].rank(ascending=False) + valid["davies_bouldin"].rank()) / 2
    best = valid.loc[valid["mean_rank"].idxmin()]
    link, metric, k = best["linkage"], best["metric"], int(best["k"])
    print("best:", link, metric, "k =", k)
    print(valid.sort_values("mean_rank").head(10).round(3).to_string())

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, score in zip(axes, ["silhouette", "davies_bouldin", "calinski_harabasz"]):
        for (lnk, m), grp in valid.groupby(["linkage", "metric"]):
            ax.plot(grp["k"], grp[score], marker="o", ms=3, label=f"{lnk} / {m}")
        ax.axvline(k, color=red, ls="--")
        ax.set_title(score)
        ax.set_xlabel("k")
    axes[0].legend(fontsize=7)
    save(fig_dir, "01_k_selection.png")
    return link, metric, k


def check_dendrogram(XS, link, metric, k, fig_dir):
    """Section 5 (dendrogram): the chosen tree, branches coloured by the final clusters.
    Every branch below the cut should belong to one cluster (mixed = 0)."""
    scipy_metric = metric
    if metric == "manhattan":                              # scipy calls it cityblock
        scipy_metric = "cityblock"
    Z = linkage(XS, method=link, metric=scipy_metric)
    cut = (Z[-k, 2] + Z[-k + 1, 2]) / 2
    for j in range(k + 2, 1, -1):                          # Z[-j] is the merge from j + 1 to j clusters
        print(f"{j + 1} -> {j} clusters: merge distance {Z[-j, 2]:.3f}")

    lab = AgglomerativeClustering(n_clusters=k, linkage=link, metric=metric).fit(XS).labels_
    lab = renumber_by_size(lab)                            # same numbering as the final model
    node = plot_dendrogram(Z, lab, cut, f"cut for k = {k}", "merge distance",
                           f"Dendrogram, last 30 merges ({link} / {metric})", fig_dir, "02_dendrogram.png")
    mixed = 0
    for j in range(len(XS) - k):                           # the merges below the cut
        if node[len(XS) + j] == -1:
            mixed += 1
    print("branches below the cut that mix two clusters:", mixed)


def stability_check(X, link, metric, k):
    """Section 6: is a 10k sample enough? Refit on two other samples and compare with the adjusted Rand index."""
    runs = []
    for seed in [RANDOM_STATE, 1, 2]:
        idx = np.sort(np.random.default_rng(seed).choice(len(X), size=10_000, replace=False))
        run_labels = AgglomerativeClustering(n_clusters=k, linkage=link, metric=metric).fit(X[idx]).labels_
        runs.append(NearestCentroid().fit(X[idx], run_labels).predict(X))
    ari = []
    for a in runs:
        row = []
        for b in runs:
            row.append(adjusted_rand_score(a, b))
        ari.append(row)
    names = ["seed 42", "seed 1", "seed 2"]
    print(pd.DataFrame(ari, index=names, columns=names).round(3).to_string())


def fit_tuned(X, XS, S, link, metric, k):
    """Section 7: refit the chosen configuration, renumber by size, assign every booking."""
    start = time.perf_counter()
    final = AgglomerativeClustering(n_clusters=k, linkage=link, metric=metric).fit(XS)
    fit_time = time.perf_counter() - start
    print(f"training time: {fit_time:.1f} s")
    final.labels_ = renumber_by_size(final.labels_)
    assigner, labels = assign_all(X, XS, final.labels_, S)
    return final, assigner, labels, fit_time


def plot_comparison(comparison, fig_dir):
    """Section 7: baseline vs tuned bar charts."""
    axes = comparison.loc[["baseline", "tuned"], ["silhouette", "davies_bouldin", "calinski_harabasz"]].plot.bar(
        subplots=True, layout=(1, 3), figsize=(12, 3.5), legend=False, rot=0)
    for ax in axes.flat:
        fmt = "%.3f"
        if ax.get_title() == "calinski_harabasz":
            fmt = "%.0f"
        ax.bar_label(ax.containers[0], fmt=fmt)
        ax.margins(y=0.15)
    save(fig_dir, "03_baseline_vs_tuned.png")


def describe_tuned(X, XS, info, baseline_labels_s, labels_s, labels, link, k, fig_dir):
    """Sections 8-9: sizes / silhouette, profile, segment mix, PCA view, effect sizes."""
    C = cluster_names(k)
    plot_sizes_silhouette(XS, labels_s, np.bincount(labels) / len(X) * 100, fig_dir, "04_sizes_silhouette.png")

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
    save(fig_dir, "05_segment_mix.png")

    # PCA view, baseline next to tuned
    pca = PCA(n_components=2, random_state=RANDOM_STATE).fit(X)
    P = pca.transform(XS)
    print("variance explained by PC1 + PC2:", round(pca.explained_variance_ratio_.sum(), 3))
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), sharex=True, sharey=True)
    panels = [(axes[0], baseline_labels_s, "Baseline (ward, k = 5)"),
              (axes[1], labels_s, f"Tuned ({link}, k = {k})")]
    for ax, lab, title in panels:
        for c in np.unique(lab):
            points = P[lab == c]
            ax.scatter(points[:, 0], points[:, 1], s=4, alpha=0.4, color=COLORS[c], label=f"C{c}")
        ax.set_title(title)
        ax.set_xlabel("PC1")
        ax.legend(markerscale=2)
    axes[0].set_ylabel("PC2")
    save(fig_dir, "06_pca_baseline_vs_tuned.png")

    # effect size = (cluster mean - overall mean) / overall std, per feature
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
    save(fig_dir, "07_effect_sizes.png")


def leakage_audit(info, labels, k, fig_dir):
    """Section 10: IsCanceled was not an input and not used to choose anything; it is only looked at here."""
    rate = info.groupby(labels)["IsCanceled"].mean() * 100
    rate.index = cluster_names(k)
    overall = info["IsCanceled"].mean() * 100
    ax = rate.plot.bar(figsize=(7, 3.5), rot=0, color=COLORS[:k], title="Cancellation rate per cluster (%)")
    ax.bar_label(ax.containers[0], fmt="%.1f")
    ax.axhline(overall, color="black", ls="--", lw=0.8, label=f"all bookings ({overall:.1f}%)")
    ax.set_ylim(0, 100)
    ax.legend(handles=ax.lines)
    save(fig_dir, "08_cancellation.png")
    print(f"cancellation per cluster: {rate.round(1).to_dict()} (all bookings {overall:.1f}%)")


# ---------------------------------------------------------------- run everything

def train():
    plt.rcParams.update(STYLE)
    results_dir, model_dir, base_figs, tuned_figs = output_dirs(NAME)
    X, info, _ = load_data()
    S = silhouette_sample(len(X))          # the same fixed 10k sample as the other notebooks
    XS = X[S]

    # agglo.ipynb
    baseline, baseline_assigner, baseline_labels, baseline_scores, baseline_time = fit_baseline(X, XS, S)
    plot_baseline(X, XS, baseline.labels_, baseline_labels, base_figs)
    describe_baseline(X, info, baseline_labels)

    # agglo_tuned.ipynb
    res, search_time = grid_search(XS)
    link, metric, k = choose_config(res, tuned_figs)
    check_dendrogram(XS, link, metric, k, tuned_figs)
    stability_check(X, link, metric, k)
    final, assigner, labels, tuned_time = fit_tuned(X, XS, S, link, metric, k)

    comparison = pd.DataFrame([baseline_scores, evaluate(XS, final.labels_)], index=["baseline", "tuned"])
    comparison.loc["change"] = comparison.loc["tuned"] - comparison.loc["baseline"]
    plot_comparison(comparison, tuned_figs)
    describe_tuned(X, XS, info, baseline.labels_, final.labels_, labels, link, k, tuned_figs)
    leakage_audit(info, labels, k, tuned_figs)

    # save the trees, the assigners and the sample (+ results and training times, required by the spec)
    comparison["fit time (s)"] = [baseline_time, tuned_time, tuned_time - baseline_time]
    linkage_metric = []
    for lnk, m in search_configs():
        linkage_metric.append(f"{lnk} / {m}")
    save_results(NAME, results_dir, model_dir, comparison, res, {
        "fitted on": "the fixed 10k sample; NearestCentroid assigns every other booking",
        "baseline": {"n_clusters": 5, "linkage": "ward", "metric": "euclidean"},
        "search_space": {"linkage / metric": linkage_metric, "k": list(K_VALUES)},
        "valid": "k >= 3 and smallest cluster >= 5% of the sample",
        "best": {"n_clusters": k, "linkage": link, "metric": metric},
        "search time (s)": search_time,
    }, {"agglo_sample_idx.npy": S,
        "agglo_baseline.joblib": baseline, "agglo_baseline_assigner.joblib": baseline_assigner,
        "agglo_tuned_assigner.joblib": assigner, "agglo_tuned.joblib": final})
