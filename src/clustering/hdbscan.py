"""HDBSCAN, converted cell by cell from Clustering/hdbscan/hdbscan.ipynb (baseline) and hdbscan_tuned.ipynb.

`from sklearn.cluster import HDBSCAN` below is an absolute import, so it loads sklearn, not this file.
- Input: the same first 5 principal components as DBSCAN (the notebook loads dbscan's density_pca.joblib;
  PCA(5, random_state=42) on the same X is refitted here and gives the same components).
  Scores are computed on the 12 model columns.
- Baseline: sklearn defaults (min_cluster_size 5), not renumbered, as in the notebook.
- Search space: min_cluster_size 500, 1000, 2000, 3000, 5000, 8000 x min_samples 10, 50, 100, 200,
  then a finer search of min_cluster_size (0.7 to 1.4 times the best) with the best min_samples.
- Valid: noise <= 15%, 2 to 15 clusters, every cluster >= 0.5%; best mean rank of silhouette and Davies-Bouldin,
  ties: higher silhouette first.
- HDBSCAN has no predict(): the saved labels_ (renumbered by size, noise = -1) are the result.
"""
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.cluster import HDBSCAN
from sklearn.decomposition import PCA
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_samples, silhouette_score

from src.clustering.common import (COLORS, NOISE, RANDOM_STATE, STYLE, load_data, output_dirs, save, save_results,
                                   silhouette_sample)

NAME = "hdbscan"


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


def rank(results):
    valid = results[(results["noise %"] <= 15) & results["clusters"].between(2, 15)
                    & (results["smallest cluster %"] >= 0.5)].copy()
    valid["mean_rank"] = (valid["silhouette"].rank(ascending=False) + valid["davies_bouldin"].rank()) / 2
    return valid.sort_values(["mean_rank", "silhouette"], ascending=[True, False])   # ties: higher silhouette first


def group_name(k):
    if k >= 0:
        return f"C{k}"
    return "noise"


def baseline_part(X, S, Xd, model_cols):
    """hdbscan.ipynb: the baseline and why it breaks into thousands of tiny clusters."""
    start = time.perf_counter()
    baseline = HDBSCAN(copy=True).fit(Xd)   # copy=True only silences a library warning
    fit_time = time.perf_counter() - start
    labels = baseline.labels_
    print(pd.DataFrame([evaluate(X, S, labels)], index=["baseline"]).round(3).to_string())
    sizes = pd.Series(labels[labels >= 0]).value_counts()
    print(pd.DataFrame({"clusters": [len(sizes)],
                        "with < 50 bookings": [(sizes < 50).sum()],
                        "with >= 1% of bookings": [(sizes >= 0.01 * len(X)).sum()],
                        "largest cluster %": [sizes.max() / len(X) * 100]}, index=["baseline"]).round(1).to_string())

    # in how many tiny clusters (< 50 bookings) every booking has the same whole-number features and segment
    data = pd.DataFrame(X, columns=model_cols)
    grid_cols = ["TotalOfSpecialRequests", "IsRepeatedGuest", "TotalGuests", "TotalNights",
                 "Complementary", "Corporate", "Direct", "Groups", "Offline TA/TO", "Online TA"]
    tiny = np.isin(labels, sizes[sizes < 50].index)
    same = data[tiny][grid_cols].groupby(labels[tiny]).nunique().max(axis=1) == 1
    print("tiny clusters:", len(same), " all whole-number features and segment the same: %.1f%%" % (same.mean() * 100))
    return baseline, fit_time


def train():
    plt.rcParams.update(STYLE)
    results_dir, model_dir, _, tuned_figs = output_dirs(NAME)
    X, info, model_cols = load_data()
    S = silhouette_sample(len(X))
    Xd = PCA(n_components=5, random_state=RANDOM_STATE).fit(X).transform(X)   # = dbscan's density_pca
    print("HDBSCAN input:", Xd.shape)

    # ---- hdbscan.ipynb ----
    baseline, baseline_time = baseline_part(X, S, Xd, model_cols)

    # ---- hdbscan_tuned.ipynb ----
    baseline_scores = evaluate(X, S, baseline.labels_)

    # 4 grid search
    rows = []
    search_start = time.perf_counter()
    for min_cluster_size in [500, 1000, 2000, 3000, 5000, 8000]:
        for min_samples in [10, 50, 100, 200]:
            model = HDBSCAN(min_cluster_size=min_cluster_size, min_samples=min_samples, copy=True, n_jobs=-1).fit(Xd)
            rows.append({"min_cluster_size": min_cluster_size, "min_samples": min_samples,
                         **evaluate(X, S, model.labels_)})
    res = pd.DataFrame(rows)

    # 5 choosing the configuration
    ranked = rank(res)
    best = ranked.iloc[0]
    print("valid configurations:", len(ranked), "of", len(res))
    print("best: min_cluster_size", best["min_cluster_size"], " min_samples", best["min_samples"])

    # 6 fine search around the best min_cluster_size: same min_samples, 0.7 to 1.4 times the best value
    fine_rows = []
    for factor in [0.7, 0.8, 0.9, 1.0, 1.15, 1.3, 1.4]:
        min_cluster_size = int(round(best["min_cluster_size"] * factor, -1))
        model = HDBSCAN(min_cluster_size=min_cluster_size, min_samples=int(best["min_samples"]),
                        copy=True, n_jobs=-1).fit(Xd)
        fine_rows.append({"min_cluster_size": min_cluster_size, **evaluate(X, S, model.labels_)})
    search_time = time.perf_counter() - search_start
    fine_ranked = rank(pd.DataFrame(fine_rows))
    BEST_MIN_CLUSTER_SIZE = int(fine_ranked.iloc[0]["min_cluster_size"])
    print("final: min_cluster_size", BEST_MIN_CLUSTER_SIZE, " min_samples", best["min_samples"])

    # 7 baseline vs tuned: refit, renumber the clusters by size (C0 = largest), noise stays -1
    start = time.perf_counter()
    final = HDBSCAN(min_cluster_size=BEST_MIN_CLUSTER_SIZE, min_samples=int(best["min_samples"]),
                    copy=True, n_jobs=-1).fit(Xd)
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
    save(tuned_figs, "01_baseline_vs_tuned.png")

    # 8 tuned clusters
    s = S[labels[S] >= 0]                        # silhouette sample without the noise
    sil = silhouette_samples(X[s], labels[s])
    share, mean_sil, negative = [], [], []
    for k in range(len(C)):
        share.append((labels == k).mean() * 100)
        mean_sil.append(sil[labels[s] == k].mean())
        negative.append((sil[labels[s] == k] < 0).mean() * 100)
    per_cluster = pd.DataFrame({"share %": share, "mean silhouette": mean_sil, "% negative silhouette": negative},
                               index=C)
    axes = per_cluster.plot.bar(subplots=True, layout=(1, 3), figsize=(13, 3.5), legend=False, rot=0)
    for ax in axes.flat:
        fmt = "%.3f" if ax.get_title() == "mean silhouette" else "%.2f"
        ax.bar_label(ax.containers[0], fmt=fmt)     # value above each bar
        ax.margins(y=0.15)
    save(tuned_figs, "02_sizes_silhouette.png")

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
    mix.plot.barh(stacked=True, figsize=(10, 3.5), title="Segment mix (% of each cluster)")
    plt.gca().invert_yaxis()
    plt.legend(bbox_to_anchor=(1, 1))
    save(tuned_figs, "03_segment_mix.png")

    # 9 PCA view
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
    save(tuned_figs, "04_pca_baseline_vs_tuned.png")

    # 10 how the clusters differ from the average booking
    desc = info.copy()
    desc["HasChildren"] = ((desc["Children"] + desc["Babies"]) > 0).astype(int)
    feats = desc[["LeadTime", "TotalNights", "TotalGuests", "ADR", "TotalOfSpecialRequests", "IsRepeatedGuest",
                  "HasChildren"]]
    effect = ((feats.groupby(group).mean() - feats.mean()) / feats.std()).loc[names]
    ax = effect.T.plot.barh(figsize=(10, 7), color=COLORS[:len(C)] + [NOISE], title="Effect size per feature")
    for bars in ax.containers:
        ax.bar_label(bars, fmt="%+.2f", fontsize=7, padding=2)   # value at the end of each bar
    ax.margins(x=0.1)                                            # room for the labels
    plt.axvline(0, color="black", lw=0.8)
    plt.gca().invert_yaxis()
    save(tuned_figs, "05_effect_sizes.png")

    summer = desc["ArrivalDateMonth"].isin(["July", "August"])
    share = summer.groupby(group).mean().loc[names] * 100
    ax = share.plot.bar(figsize=(6, 3.5), rot=0, color=COLORS[:len(C)] + [NOISE],
                        title="Bookings arriving in July–August (% of each cluster)")
    ax.bar_label(ax.containers[0], fmt="%.0f")     # value above each bar
    ax.axhline(summer.mean() * 100, color="black", ls="--", lw=0.8, label=f"all bookings ({summer.mean() * 100:.0f}%)")
    ax.legend(handles=ax.lines)     # only the dashed line
    save(tuned_figs, "06_summer_share.png")

    # 11 leakage audit
    rate = info.groupby(group)["IsCanceled"].mean().loc[names] * 100
    overall = info["IsCanceled"].mean() * 100
    ax = rate.plot.bar(figsize=(6, 3.5), rot=0, color=COLORS[:len(C)] + [NOISE],
                       title="Cancellation rate per cluster (%)")
    ax.bar_label(ax.containers[0], fmt="%.1f")     # value above each bar
    ax.axhline(overall, color="black", ls="--", lw=0.8, label=f"all bookings ({overall:.1f}%)")
    ax.set_ylim(0, 100)
    ax.legend(handles=ax.lines)     # only the dashed line
    save(tuned_figs, "07_cancellation.png")
    print(f"cancellation per cluster: {rate.round(1).to_dict()} (all bookings {overall:.1f}%)")

    # save the baseline and the tuned model (+ results and training times, required by the spec)
    comparison["fit time (s)"] = [baseline_time, tuned_time]
    res["stage"] = "grid"
    fine = pd.DataFrame(fine_rows)
    fine["min_samples"] = int(best["min_samples"])
    fine["stage"] = "fine"
    save_results(NAME, results_dir, model_dir, comparison, pd.concat([res, fine], ignore_index=True), {
        "input": "first 5 principal components of the 12 model columns (same as DBSCAN)",
        "baseline": {"min_cluster_size": 5},
        "search_space": {"min_cluster_size": [500, 1000, 2000, 3000, 5000, 8000], "min_samples": [10, 50, 100, 200],
                         "fine search factors": [0.7, 0.8, 0.9, 1.0, 1.15, 1.3, 1.4]},
        "valid": "noise <= 15%, 2 to 15 clusters, smallest cluster >= 0.5%",
        "best": {"min_cluster_size": BEST_MIN_CLUSTER_SIZE, "min_samples": int(best["min_samples"])},
        "noise label": -1,
        "search time (s)": search_time,
    }, {"hdbscan_baseline.joblib": baseline, "hdbscan_tuned.joblib": final})
