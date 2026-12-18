"""Shared setup for every classification model (LogReg, Random Forest, XGBoost, MLP).

Converted from Classifier/Model_Code/classifier_common.py. Everything the models have in common
lives here so all of them use the exact same data, split, cv folds, preprocessing and metrics,
and their results are comparable.

    from src.classification.common import (output_dirs, load_data, split_data, make_cv,
                                           make_preprocess, make_evaluator)

    RESULTS_DIR, MODEL_DIR, IMAGE_DIR = output_dirs("MLP")
    df, X, y, numeric, categorical = load_data()
    X_train, X_test, y_train, y_test = split_data(X, y)
    cv = make_cv()
    preprocess = make_preprocess(numeric, categorical)
    evaluate_classifier, results_log, fitted_models = make_evaluator(image_dir=IMAGE_DIR)
"""
import json
import re
import time

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.metrics import (ConfusionMatrixDisplay, PrecisionRecallDisplay, RocCurveDisplay, accuracy_score, average_precision_score,
                             classification_report, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (CLASSIFICATION_DATA, CONFIG, RANDOM_STATE, artifacts_dir, figures_dir,
                        tables_dir)
from src.evaluation.plots import save_fig

TARGET = CONFIG["classification"]["target"]
TEST_SIZE = CONFIG["classification"]["test_size"]
XGBOOST_DEVICE = CONFIG["classification"].get("xgboost_device", "cpu")
CV_FOLDS = CONFIG["classification"]["cv_folds"]
CLASS_NAMES = ["Not canceled", "Canceled"]

# metrics reported in cross validation
SCORING = {
    "accuracy": "accuracy",
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc",
    "pr_auc": "average_precision",
}


def output_dirs(model_name):
    """Create and return (results, model, image) folders for one model:
    outputs/tables/classification/<model>, artifacts/classification/<model>, outputs/figures/classification/<model>."""
    return (tables_dir("classification", model_name),
            artifacts_dir("classification", model_name),
            figures_dir("classification", model_name))


def load_data():
    """Load the classification data and split columns into target, inputs, numeric and categorical."""
    df = pd.read_csv(CLASSIFICATION_DATA)
    X = df.drop(columns=[TARGET])  # inputs
    y = df[TARGET]  # target
    categorical = X.select_dtypes(include=["object", "category", "string", "bool"]).columns.tolist()
    numeric = [c for c in X.columns if c not in categorical]  # everything thats not categorical
    print(f"Total features: {X.shape[1]} ({len(numeric)} numeric, {len(categorical)} categorical)")
    return df, X, y, numeric, categorical


def split_data(X, y):
    """80/20 stratified train/test split (same for every model)."""
    return train_test_split(X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE)


def make_cv():
    """5 stratified cross validation folds (same for every model)."""
    return StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)


def make_preprocess(numeric, categorical):
    """Fresh, unfitted preprocessing: each column group goes through its own pipeline."""
    return ColumnTransformer([
        # name, transformer pipeline, columns
        ("num", Pipeline([
            ("imp", SimpleImputer(strategy="median")),  # fill missing numbers with the column median
            ("sc", StandardScaler()),  # rescale each column to mean 0 std 1
        ]), numeric),
        ("cat", Pipeline([
            ("imp", SimpleImputer(strategy="most_frequent")),  # fill missing values with the most common category
            ("oh", OneHotEncoder(  # turn each category into its own 0/1 column
                handle_unknown="infrequent_if_exist",  # new categories go into the infrequent column instead of crashing
                min_frequency=0.005,  # categories with less than 0.5% merged into a single infrequent column
                sparse_output=False,  # dense output required for PCA and LDA
            )),
        ]), categorical),
    ])


def make_evaluator(n_jobs=-1, image_dir=None):
    """Return (evaluate_classifier, results_log, fitted_models).

    results_log gets one row per evaluated model, fitted_models maps name -> fitted estimator.
    Calling this again starts with empty ones, so re-running starts clean.
    n_jobs is passed to cross_validate (XGBoost uses -2 to leave a core free).
    If image_dir is given, each model's test-set confusion matrix is saved there.
    """
    results_log = []
    fitted_models = {}

    def evaluate_classifier(name, estimator, X_tr, y_tr, X_te, y_te, cv_splitter, plot_cm=True):
        cv_res = cross_validate(estimator, X_tr, y_tr, cv=cv_splitter, scoring=SCORING, n_jobs=n_jobs)  # cv on training set only

        start = time.perf_counter()
        estimator.fit(X_tr, y_tr)
        train_time = time.perf_counter() - start   # one fit on the whole training set
        fitted_models[name] = estimator

        y_pred = estimator.predict(X_te)
        y_prob = estimator.predict_proba(X_te)[:, 1]  # probability of canceled

        train_acc = estimator.score(X_tr, y_tr)  # compare with test acc to see overfitting
        test_acc = accuracy_score(y_te, y_pred)

        results_log.append({
            "Model": name,
            "CV Accuracy": f"{cv_res['test_accuracy'].mean():.4f} ± {cv_res['test_accuracy'].std():.4f}",
            "CV F1": f"{cv_res['test_f1'].mean():.4f} ± {cv_res['test_f1'].std():.4f}",
            "CV ROC-AUC": f"{cv_res['test_roc_auc'].mean():.4f} ± {cv_res['test_roc_auc'].std():.4f}",
            "Train Acc": round(train_acc, 4),
            "Test Acc": round(test_acc, 4),
            "Test Precision": round(precision_score(y_te, y_pred), 4),
            "Test Recall": round(recall_score(y_te, y_pred), 4),
            "Test F1": round(f1_score(y_te, y_pred), 4),
            "Test ROC-AUC": round(roc_auc_score(y_te, y_prob), 4),
            "Test PR-AUC": round(average_precision_score(y_te, y_prob), 4),
            "Train Time (s)": round(train_time, 2),
            "CV Fit Time (s)": round(float(cv_res["fit_time"].mean()), 2),   # mean per fold
        })

        print(f"=== {name} ===")
        print(f"Train Accuracy: {train_acc:.4f} | Test Accuracy: {test_acc:.4f}")
        print(classification_report(y_te, y_pred, target_names=CLASS_NAMES))

        if plot_cm and image_dir is not None:
            cm = confusion_matrix(y_te, y_pred)
            fig, ax = plt.subplots(figsize=(4.5, 3.8))
            ConfusionMatrixDisplay(cm, display_labels=CLASS_NAMES).plot(ax=ax, cmap="Blues", values_format="d")
            ax.set_title(f"Confusion Matrix: {name}")
            slug = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
            save_fig(image_dir / f"confusion_matrix_{slug}.png", fig)

        return estimator

    return evaluate_classifier, results_log, fitted_models


# saving results and the figures every model shares

def to_builtin(value):
    """numpy numbers can't go in json directly."""
    return value.item() if isinstance(value, np.generic) else value


def best_params_of(search):
    return {key: to_builtin(value) for key, value in search.best_params_.items()}


def plot_roc_pr(models, X_test, y_test, title, path, figsize=(12, 4.8)):
    """ROC and precision-recall curves on the test set, one line per model."""
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    for name, estimator in models.items():
        RocCurveDisplay.from_estimator(estimator, X_test, y_test, ax=axes[0], name=name)
        PrecisionRecallDisplay.from_estimator(estimator, X_test, y_test, ax=axes[1], name=name)
    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.4)   # random guess line
    axes[0].set_title(f"ROC Curves - {title} (Test Set)")
    axes[1].set_title(f"Precision-Recall Curves - {title} (Test Set)")
    save_fig(path, fig)


def plot_feature_importance(model, title, xlabel, path, top=15):
    """Top features of a tree model, with the names after one-hot encoding."""
    feature_names = model.named_steps["prep"].get_feature_names_out()
    importances = model.named_steps["clf"].feature_importances_
    feat_imp = pd.Series(importances, index=feature_names).sort_values(ascending=False).head(top)
    fig, ax = plt.subplots(figsize=(7, 5))
    feat_imp.sort_values().plot(kind="barh", ax=ax, color="steelblue")
    ax.set_title(f"Top {top} Feature Importances - {title}")
    ax.set_xlabel(xlabel)
    save_fig(path, fig)
    return feat_imp


def pca_cumulative_variance(preprocess, X_train):
    """Cumulative explained variance of PCA on the encoded training data (training set only)."""
    X_train_encoded = clone(preprocess).fit_transform(X_train)
    cum_var = np.cumsum(PCA(random_state=RANDOM_STATE).fit(X_train_encoded).explained_variance_ratio_)
    print(f"Total encoded features: {X_train_encoded.shape[1]}")
    for level in (0.80, 0.90, 0.95):
        print(f"components for {level:.0%} variance: {n_components_for(cum_var, level)}")
    return cum_var


def n_components_for(cum_var, level):
    """Smallest number of components that keeps `level` of the variance."""
    return int(np.argmax(cum_var >= level)) + 1


def plot_pca_variance(cum_var, levels, path):
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(range(1, len(cum_var) + 1), cum_var, linewidth=2)
    for level, color in zip(levels, ["orange", "green", "red"]):
        n = n_components_for(cum_var, level)
        ax.axhline(level, color=color, linestyle="--", label=f"{level:.0%} variance ({n} components)")
    ax.set_xlabel("Number of principal components")
    ax.set_ylabel("Cumulative explained variance")
    ax.set_title("PCA explained variance (training data)")
    ax.legend()
    save_fig(path, fig)


def plot_lda_projection(model, X_train, y_train, path):
    """How well the single LDA discriminant separates canceled from not canceled (training set)."""
    z = model[:-1].transform(X_train).ravel()   # everything except the classifier
    fig, ax = plt.subplots(figsize=(6.5, 4))
    ax.hist(z[y_train == 0], bins=50, alpha=0.6, density=True, label="Not Canceled (0)")
    ax.hist(z[y_train == 1], bins=50, alpha=0.6, density=True, label="Canceled (1)")
    ax.set_xlabel("LD1 projection score")
    ax.set_ylabel("Density")
    ax.set_title("1D LDA projection by booking outcome (train set)")
    ax.legend()
    save_fig(path, fig)


def save_feature_schema(X, categorical):
    """Raw columns the models expect, with options / ranges, for the app's input form."""
    schema = {}
    for col in X.columns:
        if col in categorical:
            schema[col] = {"type": "categorical", "options": sorted(X[col].unique().tolist())}
        else:
            schema[col] = {"type": "numeric", "min": float(X[col].min()), "max": float(X[col].max())}
    with (artifacts_dir("classification") / "feature_schema.json").open("w", encoding="utf-8") as f:
        json.dump(schema, f, indent=2)


def save_results(prefix, title, dirs, results_log, fitted_models, X_test, y_test, searches, best_config,
                 model_files, compress=0):
    """Everything a model run saves: comparison table, search results, best configuration,
    fitted pipelines, and ROC / PR curves (baseline alone, then every model together).

    searches: {"name": fitted search}, model_files: {"model name in results_log": "file.joblib"}.
    """
    results_dir, model_dir, image_dir = dirs
    summary = pd.DataFrame(results_log)
    print(summary.to_string(index=False))
    summary.to_csv(results_dir / f"{prefix}_comparison.csv", index=False)

    cv_results = []
    for name, search in searches.items():   # every combination tried in each search
        frame = pd.DataFrame(search.cv_results_)
        frame.insert(0, "Search", name)
        cv_results.append(frame)
    if cv_results:
        pd.concat(cv_results, ignore_index=True, sort=False).to_csv(results_dir / f"{prefix}_cv_results.csv", index=False)

    # cost of each search: fit time summed over every candidate and fold, plus the final refit
    search_time = {name: {"candidates": len(search.cv_results_["params"]),
                          "total_fit_time_s": round(float(np.sum(search.cv_results_["mean_fit_time"])) * CV_FOLDS, 1),
                          "refit_time_s": round(float(getattr(search, "refit_time_", float("nan"))), 2)}
                   for name, search in searches.items()}

    with (results_dir / f"{prefix}_best_config.json").open("w", encoding="utf-8") as f:
        json.dump({"random_state": RANDOM_STATE, "cv": f"{CV_FOLDS}-fold StratifiedKFold", **best_config,
                   "search_time": search_time},
                  f, indent=2, default=lambda v: to_builtin(v) if isinstance(v, np.generic) else str(v))

    for model_name, filename in model_files.items():
        joblib.dump(fitted_models[model_name], model_dir / filename, compress=compress)

    baseline_name = next(iter(model_files))
    plot_roc_pr({"Classifier": fitted_models[baseline_name]}, X_test, y_test, f"{title} Baseline",
                image_dir / f"{prefix}_roc_pr_curves_base.png")
    plot_roc_pr(fitted_models, X_test, y_test, title, image_dir / f"{prefix}_roc_pr_comparison.png")

    print(f"Saved {title} results to: {results_dir}")
    print(f"Saved {title} models to: {model_dir}")
    print(f"Saved {title} figures to: {image_dir}")
    return summary
