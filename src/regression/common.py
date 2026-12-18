"""Shared setup for every regression model on ADR (Linear / Ridge, Random Forest, XGBoost).

Converted from the Regression/ notebooks. The shared preprocessing (Regression/Preprocessing/preprocess.ipynb)
already wrote everything learned from the training months to Regression/Data: the time-based split
(train.csv / test.csv), the rare Country / Agent lists, the Box-Cox lambda and the CV folds.
This module only reads those files, so every model uses the same data, folds and metrics:

- every saved model predicts ADR in euros, so every metric is in €
- CV = the shared forward-chaining folds (cv_folds.json); models are chosen by CV MAE only
- the test set (May - August 2017) is scored once per model, for the report

    from src.regression.common import (output_dirs, load_data, make_cv, make_evaluator, save_results)

    dirs = output_dirs("XGBoost")
    X_train, X_test, y_train, y_test = load_data()
    cv = make_cv(X_train["MonthIdx"])
    evaluate_regressor, results_log, fitted_models = make_evaluator(image_dir=dirs[2])
"""
import json
import re
import time

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.special import boxcox, inv_boxcox
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_validate

from src.config import CONFIG, RANDOM_STATE, ROOT, artifacts_dir, figures_dir, tables_dir
from src.evaluation.plots import save_fig

TARGET = CONFIG["regression"]["target"]
DATA_DIR = ROOT / CONFIG["paths"]["regression_data"]

# ADR is stored Box-Cox transformed in train.csv / test.csv; lambda was fitted on the training months only
with (DATA_DIR / "target_transform.json").open(encoding="utf-8") as f:
    LAMBDA = json.load(f)["lambda"]

# metrics reported in cross validation (sklearn maximizes scores, so errors are negative)
SCORING = {
    "MAE": "neg_mean_absolute_error",
    "RMSE": "neg_root_mean_squared_error",
    "R2": "r2",
}


def to_boxcox(y):
    """euros -> Box-Cox scale (used by models that are fitted on the Box-Cox target)."""
    return boxcox(y, LAMBDA)


def to_euros(y):
    """Box-Cox scale -> euros."""
    return inv_boxcox(y, LAMBDA)


def output_dirs(model_name):
    """Create and return (results, model, image) folders for one model:
    outputs/tables/regression/<model>, artifacts/regression/<model>, outputs/figures/regression/<model>."""
    return (tables_dir("regression", model_name),
            artifacts_dir("regression", model_name),
            figures_dir("regression", model_name))


def load_data():
    """The shared time-based split with ADR turned back into euros. Both parts stay sorted by arrival month."""
    train = pd.read_csv(DATA_DIR / "train.csv", dtype={"Agent": str})   # agent IDs are labels, not numbers
    test = pd.read_csv(DATA_DIR / "test.csv", dtype={"Agent": str})
    X_train = train.drop(columns=[TARGET])
    X_test = test.drop(columns=[TARGET])
    y_train = pd.Series(to_euros(train[TARGET]), name=TARGET)
    y_test = pd.Series(to_euros(test[TARGET]), name=TARGET)
    print(f"train: {X_train.shape}, months {X_train['MonthIdx'].min()} to {X_train['MonthIdx'].max()} | "
          f"test: {X_test.shape}, months {X_test['MonthIdx'].min()} to {X_test['MonthIdx'].max()}")
    return X_train, X_test, y_train, y_test


def make_cv(months):
    """The shared forward-chaining folds as (training rows, validation rows) pairs.

    Each fold trains on every month before its first validation month, so the model never sees the future.
    months: MonthIdx of the training rows the model actually uses.
    """
    with (DATA_DIR / "cv_folds.json").open(encoding="utf-8") as f:
        folds = json.load(f)   # [first, last] validation MonthIdx of each fold
    t = np.asarray(months)
    cv = []
    for first, last in folds:
        train_rows = np.where(t < first)[0]
        val_rows = np.where((t >= first) & (t <= last))[0]
        cv.append((train_rows, val_rows))
    return cv


def plot_predictions(name, y_true, y_pred, path):
    """Predicted vs actual ADR on the test months, and the distribution of the errors."""
    y_true = np.asarray(y_true)
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))
    ax1.scatter(y_true, y_pred, s=4, alpha=0.2, color="#1d6c61")
    top = max(y_true.max(), y_pred.max())
    ax1.plot([0, top], [0, top], "k--", lw=1)   # perfect predictions
    ax1.set_xlabel("actual ADR (€)")
    ax1.set_ylabel("predicted ADR (€)")
    ax1.set_title(f"Predicted vs actual: {name} (test months)")
    ax2.hist(y_pred - y_true, bins=80, color="#3e89ab")
    ax2.axvline(0, color="black", lw=0.8)
    ax2.set_xlabel("prediction - actual (€)")
    ax2.set_ylabel("bookings")
    ax2.set_title("Errors")
    save_fig(path, fig)


def make_evaluator(n_jobs=-1, image_dir=None):
    """Return (evaluate_regressor, results_log, fitted_models).

    results_log gets one row per evaluated model, fitted_models maps name -> fitted estimator.
    n_jobs is passed to cross_validate (XGBoost uses 1, it already uses every core itself).
    If image_dir is given, each model's predicted-vs-actual plot on the test months is saved there.
    """
    results_log = []
    fitted_models = {}

    def evaluate_regressor(name, estimator, X_tr, y_tr, X_te, y_te, cv):
        cv_res = cross_validate(estimator, X_tr, y_tr, cv=cv, scoring=SCORING, n_jobs=n_jobs)   # training months only

        start = time.perf_counter()
        estimator.fit(X_tr, y_tr)
        fit_time = time.perf_counter() - start   # one fit on all training months
        fitted_models[name] = estimator

        pred = estimator.predict(X_te)   # euros
        test_mae = mean_absolute_error(y_te, pred)
        test_rmse = float(np.sqrt(mean_squared_error(y_te, pred)))
        test_r2 = r2_score(y_te, pred)
        bias = float(np.mean(pred - y_te))   # below 0: the model prices too low on average

        results_log.append({
            "Model": name,
            "CV MAE": round(-cv_res["test_MAE"].mean(), 3),
            "CV MAE std": round(cv_res["test_MAE"].std(), 3),
            "CV RMSE": round(-cv_res["test_RMSE"].mean(), 3),
            "CV R2": round(cv_res["test_R2"].mean(), 4),
            "Test MAE": round(test_mae, 3),
            "Test RMSE": round(test_rmse, 3),
            "Test R2": round(test_r2, 4),
            "Test bias": round(bias, 3),
            "Fit time (s)": round(fit_time, 2),
            "CV fit time (s)": round(float(cv_res["fit_time"].mean()), 2),   # mean per fold
        })

        print(f"=== {name} ===")
        print(f"CV MAE {-cv_res['test_MAE'].mean():.3f} € | Test MAE {test_mae:.3f} €, RMSE {test_rmse:.3f} €, "
              f"R2 {test_r2:.4f}, bias {bias:+.2f} €")

        if image_dir is not None:
            slug = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
            plot_predictions(name, y_te, pred, image_dir / f"predicted_vs_actual_{slug}.png")
        return estimator

    return evaluate_regressor, results_log, fitted_models


# saving results and the figures every model shares

def json_default(value):
    """numpy numbers can't go in json directly; anything else unknown is written as text."""
    if isinstance(value, np.generic):
        return value.item()
    return str(value)


def best_params_of(search):
    """best_params_ of a sklearn search without the pipeline prefixes (regressor__model__alpha -> alpha)."""
    params = {}
    for key, value in search.best_params_.items():
        params[key.split("__")[-1]] = json_default(value) if isinstance(value, np.generic) else value
    return params


def plot_feature_importance(importances, title, xlabel, path, top=15):
    """Top `top` values of a Series (feature name -> importance) as a horizontal bar chart."""
    top_values = importances.sort_values(ascending=False).head(top).sort_values()
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(top_values.index, top_values.values, color="#1d6c61")
    ax.set_title(f"Top {top} features - {title}")
    ax.set_xlabel(xlabel)
    save_fig(path, fig)


def save_results(prefix, title, dirs, results_log, fitted_models, best_config, model_files, cv_results=None):
    """Everything a model run saves: comparison table, search results, best configuration and fitted models.

    model_files: {"model name in results_log": "file.joblib"}, cv_results: DataFrame of every setting tried.
    """
    results_dir, model_dir, _ = dirs
    summary = pd.DataFrame(results_log)
    print(summary.to_string(index=False))
    summary.to_csv(results_dir / f"{prefix}_comparison.csv", index=False)

    if cv_results is not None:
        cv_results.to_csv(results_dir / f"{prefix}_cv_results.csv", index=False)

    config = {
        "random_state": RANDOM_STATE,
        "cv": "shared forward-chaining time folds (Regression/Data/cv_folds.json)",
        "target": f"{TARGET} in euros (stored Box-Cox, lambda = {LAMBDA:.4f})",
        **best_config,
    }
    with (results_dir / f"{prefix}_best_config.json").open("w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, default=json_default)

    for model_name, filename in model_files.items():
        joblib.dump(fitted_models[model_name], model_dir / filename)

    print(f"Saved {title} results to: {results_dir}")
    print(f"Saved {title} models to: {model_dir}")
    return summary
