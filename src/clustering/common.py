"""Shared setup for the clustering scripts: only the parts every Clustering/ notebook repeats identically.

Each algorithm script (kmeans.py, agglo.py, gmm.py, dbscan.py, hdbscan.py) follows its two notebooks
(<algo>.ipynb = baseline, <algo>_tuned.ipynb = search + tuned model) cell by cell, with the same figure names.
"""
import json

import joblib
import matplotlib.pyplot as plt
import numpy as np

from src.clustering.preprocess import build_data, save_data
from src.config import RANDOM_STATE, artifacts_dir, figures_dir, tables_dir
from src.evaluation.plots import save_fig

SAMPLE_SIZE = 10_000
COLORS = list(plt.cm.tab10.colors)   # matplotlib default colours, all clearly different
NOISE = "black"
STYLE = {"axes.grid": True, "grid.color": "0.9", "axes.axisbelow": True,
         "axes.spines.top": False, "axes.spines.right": False,
         # the default colour cycle, set explicitly: with main.py --model all, agglo.py (its own palette) runs in
         # the same process, while each notebook had its own kernel
         "axes.prop_cycle": plt.cycler(color=plt.cm.tab10.colors)}


def output_dirs(algo):
    """(results, model, baseline figures, tuned figures) folders of one algorithm:
    outputs/tables/clustering/<algo>, artifacts/trained/clustering/<algo>,
    outputs/figures/clustering/<algo>/baseline and /tuned (the same layout as Clustering/<algo>/figs)."""
    return (tables_dir("clustering", algo), artifacts_dir("clustering", algo),
            figures_dir("clustering", algo, "baseline"), figures_dir("clustering", algo, "tuned"))


def load_data():
    """(X, info, model columns). X = the 12 scaled model columns (H2_Cleaned_clustering.csv),
    info = raw columns of the same bookings in the same order (H2_notdropped.csv), only used to describe clusters."""
    X_df, info, scaler = build_data()
    save_data(X_df, info, scaler)   # the app reads X.csv / info.csv, so it matches the models trained now
    print("bookings:", len(X_df), " model features:", X_df.shape[1])
    return X_df.to_numpy(), info, list(X_df.columns)


def silhouette_sample(n):
    """The fixed silhouette sample of every notebook."""
    rng = np.random.default_rng(RANDOM_STATE)
    return np.sort(rng.choice(n, size=SAMPLE_SIZE, replace=False))


def save(fig_dir, name):
    """Same as the notebooks' save(): tight layout, 150 dpi, then close the figure."""
    save_fig(fig_dir / name)


def most_common(values):
    """Most frequent value of a column (the notebooks' s.value_counts().index[0])."""
    return values.value_counts().index[0]


def json_default(value):
    """numpy numbers can't go in json directly; anything else unknown is written as text."""
    if isinstance(value, np.generic):
        return value.item()
    return str(value)


def save_results(prefix, results_dir, model_dir, comparison, search_results, best_config, models):
    """Comparison table, every configuration tried, best configuration and the fitted models.
    models: {"file name": object}; .npy files are saved with numpy, everything else with joblib (same names as
    Clustering/<algo>/model)."""
    comparison.round(4).to_csv(results_dir / f"{prefix}_comparison.csv")
    search_results.round(4).to_csv(results_dir / f"{prefix}_search_results.csv", index=False)
    config = {"random_state": RANDOM_STATE, "silhouette sample": SAMPLE_SIZE, **best_config}
    with (results_dir / f"{prefix}_best_config.json").open("w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, default=json_default)
    for filename, obj in models.items():
        if filename.endswith(".npy"):
            np.save(model_dir / filename, obj)
        else:
            joblib.dump(obj, model_dir / filename)
    print(comparison.round(3).to_string())
    print(f"Saved results to: {results_dir}")
    print(f"Saved models to: {model_dir}")
