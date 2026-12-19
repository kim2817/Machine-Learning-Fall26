"""DBSCAN, converted cell by cell from Clustering/dbscan/dbscan.ipynb (baseline) and dbscan_tuned.ipynb.

- Input: the first 5 principal components of the 12 model columns. In the 12 columns two bookings from different
  segments are always at least 1 apart, more than the default eps, so clusters could never mix segments
  (section 2 of the baseline compares 12 / 8 / 5 / 3 dimensions). Scores are computed on the 12 model columns.
- Baseline: sklearn defaults (eps 0.5, min_samples 5) on the 5 components (not renumbered, as in the notebook).
- Search space: min_samples 10, 25, 50, 100, 200, 400 x eps 0.3 to 1.0 in steps of 0.1 (k-distance curves).
- Valid: noise <= 15%, 2 to 15 clusters, every cluster >= 0.5%; best mean rank of silhouette and Davies-Bouldin.
- DBSCAN has no predict(): the saved labels_ (renumbered by size, noise = -1) are the result.
"""
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_samples, silhouette_score
from sklearn.neighbors import NearestNeighbors

from src.clustering.common import (COLORS, NOISE, RANDOM_STATE, STYLE, load_data, output_dirs, save, save_results,
                                   silhouette_sample)

NAME = "dbscan"


def evaluate(X, S, labels):
    clustered = labels >= 0                                    # noise (-1) is left out of the scores
    sizes = np.bincount(labels[clustered]) if clustered.any() else np.array([0])
    scores = {"clusters": labels.max() + 1,
              "noise %": (~clustered).mean() * 100,
              "smallest cluster %": sizes.min() / len(labels) * 100}
    if labels.max() < 1:                                       # the scores need at least 2 clusters
        return scores
    s = S[clustered[S]]
    scores["silhouette"] = silhouette_score(X[s], labels[s])
    scores["davies_bouldin"] = davies_bouldin_score(X[clustered], labels[clustered])
    scores["calinski_harabasz"] = calinski_harabasz_score(X[clustered], labels[clustered])
    return scores


def segment_purity(info, labels):
    """Share of clustered bookings that are in their cluster's most common segment (1.0 = clusters are segments)."""
    clustered = labels >= 0
    table = pd.crosstab(labels[clustered], info["Segment"][clustered])
    return table.max(axis=1).sum() / clustered.sum()


def group_name(k):
    if k >= 0:
        return f"C{k}"
    return "noise"


def baseline_part(X, S, info):
    """dbscan.ipynb: choice of the input dimension, the 5-component input and the baseline."""
    print("share of the largest channel:", round(info["Segment"].value_counts(normalize=True).iloc[0], 3))
    variance = np.cumsum(PCA().fit(X).explained_variance_ratio_) * 100
    rows = []
    for n in [12, 8, 5, 3]:
        Z = X if n == 12 else PCA(n_components=n, random_state=RANDOM_STATE).fit_transform(X)
        labels = DBSCAN().fit(Z).labels_
        rows.append({"input": "12 model columns" if n == 12 else f"first {n} components",
                     "variance kept %": variance[n - 1], "clusters": labels.max() + 1,
                     "noise %": (labels < 0).mean() * 100, "segment purity": segment_purity(info, labels)})
    print(pd.DataFrame(rows).set_index("input").round(3).to_string())

    density_pca = PCA(n_components=5, random_state=RANDOM_STATE).fit(X)
    Xd = density_pca.transform(X)

    start = time.perf_counter()
    baseline = DBSCAN().fit(Xd)
    fit_time = time.perf_counter() - start
    labels = baseline.labels_
    print(pd.DataFrame([evaluate(X, S, labels)], index=["baseline"]).round(3).to_string())
    sizes = pd.Series(labels[labels >= 0]).value_counts()
    print(pd.DataFrame({"clusters": [len(sizes)],
                        "with < 50 bookings": [(sizes < 50).sum()],
                        "with >= 1% of bookings": [(sizes >= 0.01 * len(X)).sum()],
                        "largest cluster %": [sizes.max() / len(X) * 100]}, index=["baseline"]).round(1).to_string())
    return density_pca, Xd, baseline, fit_time


def train():
    plt.rcParams.update(STYLE)
    results_dir, model_dir, _, tuned_figs = output_dirs(NAME)
    X, info, _ = load_data()
    S = silhouette_sample(len(X))

    # ---- dbscan.ipynb ----
    density_pca, Xd, baseline, baseline_time = baseline_part(X, S, info)

    # ---- dbscan_tuned.ipynb ----
    baseline_scores = evaluate(X, S, baseline.labels_)

    # 3 k-distance curves: distance to the min_samples-th nearest neighbour, sorted
    plt.figure(figsize=(10, 4))
    for min_samples in [10, 25, 50, 100, 200, 400]:
        distances, _ = NearestNeighbors(n_neighbors=min_samples).fit(Xd).kneighbors(Xd)
        plt.plot(np.linspace(0, 100, len(Xd)), np.sort(distances[:, -1]), label=f"min_samples = {min_samples}")
    plt.axhspan(0.3, 1.0, color="lightgrey", alpha=0.5, label="eps searched (0.3 to 1.0)")
    plt.ylim(0, 2.5)
    plt.xlabel("bookings, sorted (%)")
    plt.ylabel("distance to the min_samples-th neighbour")
    plt.title("k-distance curves")
    plt.legend()
    save(tuned_figs, "01_k_distance.png")

    # 4 grid search over eps and min_samples
    rows = []
    search_start = time.perf_counter()
    for min_samples in [10, 25, 50, 100, 200, 400]:
        for eps in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
            model = DBSCAN(eps=eps, min_samples=min_samples, n_jobs=-1).fit(Xd)
            rows.append({"eps": eps, "min_samples": min_samples, **evaluate(X, S, model.labels_)})
    search_time = time.perf_counter() - search_start
    res = pd.DataFrame(rows)
    res["valid"] = (res["noise %"] <= 15) & res["clusters"].between(2, 15) & (res["smallest cluster %"] >= 0.5)
    print("valid configurations:", res["valid"].sum(), "of", len(res))

    # 5 choosing eps and min_samples
    valid = res[res["valid"]].drop(columns="valid")
    valid["mean_rank"] = (valid["silhouette"].rank(ascending=False) + valid["davies_bouldin"].rank()) / 2
    best = valid.loc[valid["mean_rank"].idxmin()]
    BEST_EPS, BEST_MIN_SAMPLES = best["eps"], int(best["min_samples"])
    print("best: eps", BEST_EPS, " min_samples", BEST_MIN_SAMPLES)
    print(valid.sort_values("mean_rank").round(3).to_string())

    # 6 baseline vs tuned: refit, renumber the clusters by size (C0 = largest), noise stays -1
    start = time.perf_counter()
    final = DBSCAN(eps=BEST_EPS, min_samples=BEST_MIN_SAMPLES, n_jobs=-1).fit(Xd)
    tuned_time = time.perf_counter() - start
    order = pd.Series(final.labels_[final.labels_ >= 0]).value_counts().index   # old cluster ids, largest first
    new_id = {}
    for new, old in enumerate(order):
        new_id[old] = new
    new_labels = []
    for old in final.labels_:
        new_labels.append(new_id.get(old, -1))     # noise (-1) stays -1
    final.labels_ = np.array(new_labels)
    labels = final.labels_
    C = [f"C{k}" for k in range(labels.max() + 1)]

    comparison = pd.DataFrame([baseline_scores, evaluate(X, S, labels)], index=["baseline", "tuned"]).round(3)
    axes = comparison[["silhouette", "davies_bouldin", "calinski_harabasz", "noise %", "clusters"]].plot.bar(
        subplots=True, layout=(1, 5), figsize=(16, 3.5), legend=False, rot=0)
    for ax in axes.flat:
        ax.bar_label(ax.containers[0])     # value above each bar
        ax.margins(y=0.15)
    save(tuned_figs, "02_baseline_vs_tuned.png")

    # 7 tuned clusters
    s = S[labels[S] >= 0]                        # silhouette sample without the noise
    sil = silhouette_samples(X[s], labels[s])
    share, mean_sil, negative = [], [], []
    for k in range(len(C)):
        share.append((labels == k).mean() * 100)
        mean_sil.append(sil[labels[s] == k].mean())
        negative.append((sil[labels[s] == k] < 0).mean() * 100)
    per_cluster = pd.DataFrame({"share %": share, "mean silhouette": mean_sil, "% negative silhouette": negative},
                               index=C)
    axes = per_cluster.plot.bar(subplots=True, layout=(1, 3), figsize=(15, 3.5), legend=False, rot=0)
    for ax in axes.flat:
        fmt = "%.3f" if ax.get_title() == "mean silhouette" else "%.1f"
        ax.bar_label(ax.containers[0], fmt=fmt)     # value above each bar
        ax.margins(y=0.15)
    save(tuned_figs, "03_sizes_silhouette.png")

    names = C + ["noise"]
    group = pd.Series(labels, name="cluster").map(group_name)
    g = info.groupby(group)
    prof = pd.DataFrame({
        "lead time (median days)": g["LeadTime"].median(),
        "nights (median)": g["TotalNights"].median(),
        "guests (mean)": g["TotalGuests"].mean(),
        "ADR (median)": g["ADR"].median(),
        "special requests (mean)": g["TotalOfSpecialRequests"].mean(),
        "repeat guests %": g["IsRepeatedGuest"].mean() * 100,
    }).loc[names]
    print(prof.round(1).to_string())

    mix = pd.crosstab(group, info["Segment"], normalize="index").loc[names] * 100
    mix.plot.barh(stacked=True, figsize=(10, 5), title="Segment mix (% of each cluster)")
    plt.gca().invert_yaxis()
    plt.legend(bbox_to_anchor=(1, 1))
    save(tuned_figs, "04_segment_mix.png")

    # 8 PCA view, noise is black
    pca = PCA(n_components=2).fit(X)
    P = pca.transform(X[S])
    print("variance explained by PC1 + PC2:", round(pca.explained_variance_ratio_.sum(), 3))
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), sharex=True, sharey=True)
    for ax, model_labels, title in [(axes[0], baseline.labels_, "Baseline"), (axes[1], labels, "Tuned")]:
        lab = model_labels[S]
        ax.scatter(P[lab < 0, 0], P[lab < 0, 1], s=4, color=NOISE, label="noise")
        for k in range(lab.max() + 1):
            ax.scatter(P[lab == k, 0], P[lab == k, 1], s=4, alpha=0.4, color=COLORS[k % len(COLORS)], label=f"C{k}")
        ax.set_title(f"{title} ({model_labels.max() + 1} clusters)")
        ax.set_xlabel("PC1")
    axes[0].set_ylabel("PC2")
    axes[1].legend(markerscale=3)
    save(tuned_figs, "05_pca_baseline_vs_tuned.png")

    # 9 how the clusters differ from the average booking
    desc = info.copy()
    desc["HasChildren"] = ((desc["Children"] + desc["Babies"]) > 0).astype(int)
    feats = desc[["LeadTime", "TotalNights", "TotalGuests", "ADR", "TotalOfSpecialRequests", "IsRepeatedGuest",
                  "HasChildren"]]
    effect = ((feats.groupby(group).mean() - feats.mean()) / feats.std()).loc[names]
    ax = effect.T.plot.barh(figsize=(10, 15), width=0.85, color=COLORS[:len(C)] + [NOISE],
                            title="Effect size per feature")
    for bars in ax.containers:
        ax.bar_label(bars, fmt="%+.2f", fontsize=7, padding=2)   # value at the end of each bar
    ax.margins(x=0.1)                                            # room for the labels
    plt.axvline(0, color="black", lw=0.8)
    plt.gca().invert_yaxis()
    save(tuned_figs, "06_effect_sizes.png")

    summer = desc["ArrivalDateMonth"].isin(["July", "August"])
    share = summer.groupby(group).mean().loc[names] * 100
    ax = share.plot.bar(figsize=(9, 3.5), rot=0, color=COLORS[:len(C)] + [NOISE],
                        title="Bookings arriving in July–August (% of each cluster)")
    ax.bar_label(ax.containers[0], fmt="%.0f")     # value above each bar
    ax.axhline(summer.mean() * 100, color="black", ls="--", lw=0.8, label=f"all bookings ({summer.mean() * 100:.0f}%)")
    ax.legend(handles=ax.lines)     # only the dashed line
    save(tuned_figs, "07_summer_share.png")

    # 10 leakage audit: IsCanceled was not an input and not used to pick any hyperparameter
    rate = info.groupby(group)["IsCanceled"].mean().loc[names] * 100
    overall = info["IsCanceled"].mean() * 100
    ax = rate.plot.bar(figsize=(9, 3.5), rot=0, color=COLORS[:len(C)] + [NOISE],
                       title="Cancellation rate per cluster (%)")
    ax.bar_label(ax.containers[0], fmt="%.1f")     # value above each bar
    ax.axhline(overall, color="black", ls="--", lw=0.8, label=f"all bookings ({overall:.1f}%)")
    ax.set_ylim(0, 100)
    ax.legend(handles=ax.lines)     # only the dashed line
    save(tuned_figs, "08_cancellation.png")
    print(f"cancellation per cluster: {rate.round(1).to_dict()} (all bookings {overall:.1f}%)")

    # save the input, the baseline and the tuned model (+ results and training times, required by the spec)
    comparison["fit time (s)"] = [baseline_time, tuned_time]
    save_results(NAME, results_dir, model_dir, comparison, res, {
        "input": "first 5 principal components of the 12 model columns",
        "baseline": {"eps": 0.5, "min_samples": 5},
        "search_space": {"eps": [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0], "min_samples": [10, 25, 50, 100, 200, 400]},
        "valid": "noise <= 15%, 2 to 15 clusters, smallest cluster >= 0.5%",
        "best": {"eps": float(BEST_EPS), "min_samples": BEST_MIN_SAMPLES},
        "noise label": -1,
        "search time (s)": search_time,
    }, {"density_pca.joblib": density_pca, "dbscan_baseline.joblib": baseline, "dbscan_tuned.joblib": final})
