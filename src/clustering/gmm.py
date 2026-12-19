"""Gaussian Mixture, converted cell by cell from Clustering/gmm/gmm.ipynb (baseline) and gmm_tuned.ipynb.

- Input: the 12 model columns rotated onto their 11 principal components. The six Segment columns always add up to
  the same value, so one direction has zero variance and a full covariance can't be inverted. The rotation keeps
  every distance between bookings; the scores are computed on the 12 model columns.
- Baseline: sklearn defaults except n_components = 5 (not reordered, as in the notebook).
- Search space: n_components 2 to 10 x covariance_type full / tied / diag / spherical
  x reg_covar 1e-6, 1e-3, 1e-2, 1e-1, n_init = 3.
- Valid: converged and smallest cluster >= 2%; best mean rank of silhouette and Davies-Bouldin,
  ties: higher silhouette first. BIC is not used (see the notebook).
- Final model: components reordered by size, so predict() gives C0 = largest.
"""
import time

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import calinski_harabasz_score, davies_bouldin_score, silhouette_samples, silhouette_score
from sklearn.mixture import GaussianMixture

from src.clustering.common import (COLORS, RANDOM_STATE, STYLE, load_data, output_dirs, save, save_results,
                                   silhouette_sample)

NAME = "gmm"


def evaluate(X, S, Xg, model):
    labels = model.predict(Xg)
    sizes = np.bincount(labels, minlength=model.n_components)
    proba = model.predict_proba(Xg).max(axis=1)
    return {"clusters": (sizes > 0).sum(),
            "smallest cluster %": sizes.min() / len(labels) * 100,
            "silhouette": silhouette_score(X[S], labels[S]),
            "davies_bouldin": davies_bouldin_score(X, labels),
            "calinski_harabasz": calinski_harabasz_score(X, labels),
            "certain %": (proba >= 0.999).mean() * 100}     # bookings assigned with probability >= 0.999


def baseline_part(X, S, info):
    """gmm.ipynb: the 11-component input, the baseline and why every booking is assigned with certainty."""
    print("smallest variance in the 12 columns:", round(abs(np.linalg.eigvalsh(np.cov(X.T)).min()), 6))
    gmm_pca = PCA(n_components=11, random_state=RANDOM_STATE).fit(X)
    Xg = gmm_pca.transform(X)
    print("smallest variance in the 11 components:", round(np.linalg.eigvalsh(np.cov(Xg.T)).min(), 3))

    start = time.perf_counter()
    baseline = GaussianMixture(n_components=5, random_state=RANDOM_STATE).fit(Xg)
    fit_time = time.perf_counter() - start
    labels = baseline.predict(Xg)

    proba = baseline.predict_proba(Xg).max(axis=1)   # probability of each booking's own cluster
    certain = []
    for k in range(5):
        certain.append((proba[labels == k] >= 0.999).mean() * 100)
    print(pd.DataFrame({"share %": np.bincount(labels) / len(X) * 100,
                        "assigned with probability >= 0.999 (%)": certain},
                       index=[f"C{k}" for k in range(5)]).round(1).to_string())

    # why: share of each component's bookings with the component's most common whole-number value
    whole = ["TotalOfSpecialRequests", "IsRepeatedGuest", "TotalGuests", "TotalNights"]
    same = info[whole].groupby(labels).agg(share_of_most_common)
    same.index = [f"C{k}" for k in range(5)]
    print(same.round(3).to_string())
    return gmm_pca, Xg, baseline, fit_time


def share_of_most_common(values):
    """Share of the most frequent value (the notebook's s.value_counts(normalize=True).iloc[0])."""
    return values.value_counts(normalize=True).iloc[0]


def train():
    plt.rcParams.update(STYLE)
    results_dir, model_dir, _, tuned_figs = output_dirs(NAME)
    X, info, _ = load_data()
    S = silhouette_sample(len(X))

    # ---- gmm.ipynb ----
    gmm_pca, Xg, baseline, baseline_time = baseline_part(X, S, info)

    # ---- gmm_tuned.ipynb ----
    baseline_scores = evaluate(X, S, Xg, baseline)
    print(pd.DataFrame([baseline_scores], index=["baseline (5 components, full)"]).round(3).to_string())

    # 4 grid search
    rows = []
    search_start = time.perf_counter()
    for n_components in range(2, 11):
        for covariance_type in ["full", "tied", "diag", "spherical"]:
            for reg_covar in [1e-6, 1e-3, 1e-2, 1e-1]:
                model = GaussianMixture(n_components=n_components, covariance_type=covariance_type,
                                        reg_covar=reg_covar, n_init=3, random_state=RANDOM_STATE).fit(Xg)
                rows.append({"n_components": n_components, "covariance_type": covariance_type,
                             "reg_covar": reg_covar, "converged": model.converged_, **evaluate(X, S, Xg, model),
                             "BIC": model.bic(Xg)})
    search_time = time.perf_counter() - search_start
    res = pd.DataFrame(rows)

    # 5 choosing the configuration
    valid = res[res["converged"] & (res["smallest cluster %"] >= 2)].copy()
    valid["mean_rank"] = (valid["silhouette"].rank(ascending=False) + valid["davies_bouldin"].rank()) / 2
    valid = valid.sort_values(["mean_rank", "silhouette"], ascending=[True, False])   # ties: higher silhouette first
    best = valid.iloc[0]
    print("valid configurations:", len(valid), "of", len(res))
    print("best:", int(best["n_components"]), "components,", best["covariance_type"], ", reg_covar", best["reg_covar"])
    print(res.groupby("reg_covar")["certain %"].median().round(1).to_string())

    # 6 baseline vs tuned: refit, components reordered by size
    start = time.perf_counter()
    final = GaussianMixture(n_components=int(best["n_components"]), covariance_type=best["covariance_type"],
                            reg_covar=best["reg_covar"], n_init=3, random_state=RANDOM_STATE).fit(Xg)
    tuned_time = time.perf_counter() - start
    order = np.argsort(-np.bincount(final.predict(Xg)))     # old cluster ids, largest first
    final.weights_ = final.weights_[order]
    final.means_ = final.means_[order]
    final.covariances_ = final.covariances_[order]
    final.precisions_ = final.precisions_[order]
    final.precisions_cholesky_ = final.precisions_cholesky_[order]
    labels = final.predict(Xg)
    C = [f"C{k}" for k in range(final.n_components)]

    comparison = pd.DataFrame([baseline_scores, evaluate(X, S, Xg, final)], index=["baseline", "tuned"]).round(3)
    axes = comparison[["silhouette", "davies_bouldin", "calinski_harabasz", "clusters", "certain %"]].plot.bar(
        subplots=True, layout=(1, 5), figsize=(16, 3.5), legend=False, rot=0)
    for ax in axes.flat:
        ax.bar_label(ax.containers[0])     # value above each bar
        ax.margins(y=0.15)
    save(tuned_figs, "01_baseline_vs_tuned.png")

    # 7 tuned clusters
    sil = silhouette_samples(X[S], labels[S])
    mean_sil, negative = [], []
    for k in range(len(C)):
        mean_sil.append(sil[labels[S] == k].mean())
        negative.append((sil[labels[S] == k] < 0).mean() * 100)
    per_cluster = pd.DataFrame({"share %": np.bincount(labels) / len(X) * 100,
                                "mean silhouette": mean_sil, "% negative silhouette": negative}, index=C)
    axes = per_cluster.plot.bar(subplots=True, layout=(1, 3), figsize=(13, 3.5), legend=False, rot=0)
    for ax in axes.flat:
        fmt = "%.3f" if ax.get_title() == "mean silhouette" else "%.1f"
        ax.bar_label(ax.containers[0], fmt=fmt)     # value above each bar
        ax.margins(y=0.15)
    save(tuned_figs, "02_sizes_silhouette.png")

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
    save(tuned_figs, "03_segment_mix.png")

    # 8 PCA view
    pca = PCA(n_components=2).fit(X)
    P = pca.transform(X[S])
    print("variance explained by PC1 + PC2:", round(pca.explained_variance_ratio_.sum(), 3))
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5), sharex=True, sharey=True)
    for ax, model_labels, title in [(axes[0], baseline.predict(Xg), "Baseline"), (axes[1], labels, "Tuned")]:
        lab = model_labels[S]
        for k in range(model_labels.max() + 1):
            ax.scatter(P[lab == k, 0], P[lab == k, 1], s=4, alpha=0.4, color=COLORS[k], label=f"C{k}")
        ax.set_title(f"{title} ({model_labels.max() + 1} clusters)")
        ax.set_xlabel("PC1")
        ax.legend(markerscale=3)
    axes[0].set_ylabel("PC2")
    save(tuned_figs, "04_pca_baseline_vs_tuned.png")

    # 9 how the clusters differ from the average booking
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
    save(tuned_figs, "05_effect_sizes.png")

    summer = desc["ArrivalDateMonth"].isin(["July", "August"])
    share = summer.groupby(labels).mean() * 100
    share.index = C
    ax = share.plot.bar(figsize=(7, 3.5), rot=0, color=COLORS[:len(C)],
                        title="Bookings arriving in July–August (% of each cluster)")
    ax.bar_label(ax.containers[0], fmt="%.0f")     # value above each bar
    ax.axhline(summer.mean() * 100, color="black", ls="--", lw=0.8, label=f"all bookings ({summer.mean() * 100:.0f}%)")
    ax.legend(handles=ax.lines)     # only the dashed line
    save(tuned_figs, "06_summer_share.png")

    # 10 leakage audit: IsCanceled was not an input and not used to pick any hyperparameter
    rate = info.groupby(labels)["IsCanceled"].mean() * 100
    rate.index = C
    overall = info["IsCanceled"].mean() * 100
    ax = rate.plot.bar(figsize=(7, 3.5), rot=0, color=COLORS[:len(C)], title="Cancellation rate per cluster (%)")
    ax.bar_label(ax.containers[0], fmt="%.1f")     # value above each bar
    ax.axhline(overall, color="black", ls="--", lw=0.8, label=f"all bookings ({overall:.1f}%)")
    ax.set_ylim(0, 100)
    ax.legend(handles=ax.lines)     # only the dashed line
    save(tuned_figs, "07_cancellation.png")
    print(f"cancellation per cluster: {rate.round(1).to_dict()} (all bookings {overall:.1f}%)")

    # save the input, the baseline and the tuned model (+ results and training times, required by the spec)
    comparison["fit time (s)"] = [baseline_time, tuned_time]
    save_results(NAME, results_dir, model_dir, comparison, res, {
        "input": "first 11 principal components of the 12 model columns",
        "baseline": {"n_components": 5, "other": "sklearn defaults"},
        "search_space": {"n_components": list(range(2, 11)), "covariance_type": ["full", "tied", "diag", "spherical"],
                         "reg_covar": [1e-6, 1e-3, 1e-2, 1e-1], "n_init": 3},
        "valid": "converged and smallest cluster >= 2%",
        "best": {"n_components": int(best["n_components"]), "covariance_type": best["covariance_type"],
                 "reg_covar": float(best["reg_covar"]), "n_init": 3},
        "search time (s)": search_time,
    }, {"gmm_input_pca.joblib": gmm_pca, "gmm_baseline.joblib": baseline, "gmm_tuned.joblib": final})
