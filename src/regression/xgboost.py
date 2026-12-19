"""XGBoost: baseline and tuned, converted from Regression/XGBoost/*.ipynb (the deployed regressor).

`from xgboost import XGBRegressor` below is an absolute import, so it loads the library, not this file,
as long as this module is run through main.py (python main.py train --task regression --model xgboost).
- Columns: XGBoost/preprocess.ipynb drops (ArrivalDateYear, TotalGuests, ArrivalDateMonth, LeadTime,
  StaysInWeekendNights, each tested there on CV MAE); text columns become pandas categories.
- Target: gamma objective on euros, so the model predicts euros directly.
- Tuning: Optuna (TPE), trial 0 = the baseline settings. In every fold early stopping picks the number of trees
  on the LAST training month of that fold, never on the scored validation months.
- The saved models are bare XGBRegressors on the 25 engineered columns, the same input as app/inference.py builds.
"""
import os
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import optuna
import pandas as pd
from sklearn.metrics import mean_absolute_error
from xgboost import XGBRegressor

from src.regression.common import (CONFIG, load_data, make_cv, make_evaluator, output_dirs,
                                   plot_feature_importance, save_results)

NAME = "XGBoost"
SEED = 1738   # same seed as Regression/XGBoost/baseline.ipynb and tuned.ipynb (not config.yaml's random_state)
N_TRIALS = CONFIG["regression"]["xgboost_trials"]
CATEGORICAL = ["Meal", "Country", "MarketSegment", "DistributionChannel", "IsRepeatedGuest", "ReservedRoomType",
               "DepositType", "CustomerType", "HasCompany", "Agent"]
DROP = ["ArrivalDateYear", "TotalGuests", "ArrivalDateMonth", "LeadTime", "StaysInWeekendNights"]

# fixed in every model; only the hyperparameters in objective() are searched
FIXED_PARAMS = {
    "objective": "reg:gamma",   # on euros: predicts log(price), so features change the price by a percentage
    "tree_method": "hist",
    "enable_categorical": True,
    "random_state": SEED,
}
BASELINE_PARAMS = {"n_estimators": 300, "learning_rate": 0.1, "max_depth": 6, "min_child_weight": 1,
                   "subsample": 0.8, "colsample_bytree": 0.8, "reg_lambda": 1}
SEARCH_SPACE = {   # written to the best-config file
    "learning_rate": "0.02 - 0.2 (log)",
    "max_depth": "2 - 12",
    "min_child_weight": "1 - 100 (log)",
    "subsample": "0.5 - 1.0",
    "colsample_bytree": "0.2 - 1.0",
    "reg_lambda": "0.01 - 500 (log)",
}
MODEL_FILES = {"XGBoost (Baseline)": "xgboost_baseline.joblib", "XGBoost (Tuned)": "xgboost_tuned.joblib"}


def prepare(X_train, X_test):
    """Drop the columns removed in XGBoost/preprocess.ipynb and turn the text columns into categories
    (category lists from the training months; the test set reuses them)."""
    X_train = X_train.drop(columns=DROP)
    X_test = X_test.drop(columns=DROP)
    for col in CATEGORICAL:
        X_train[col] = X_train[col].astype("category")
        X_test[col] = pd.Categorical(X_test[col], categories=X_train[col].cat.categories)
    # a test value never seen in training would silently become NaN
    assert not X_test[CATEGORICAL].isna().any().any(), X_test[CATEGORICAL].isna().sum()
    return X_train, X_test


def score_fold(X, y, months, params, train_rows, val_rows, n_jobs):
    """CV MAE of one fold and the number of trees early stopping picked for it."""
    # 1) early stopping picks the number of trees: it watches the LAST training month, never the validation fold
    last = months[train_rows] == months[train_rows].max()
    fit_rows = train_rows[~last]
    stop_rows = train_rows[last]
    model = XGBRegressor(**FIXED_PARAMS, **params, eval_metric="mae", n_estimators=3000,
                         early_stopping_rounds=50, n_jobs=n_jobs)
    model.fit(X.iloc[fit_rows], y.iloc[fit_rows], eval_set=[(X.iloc[stop_rows], y.iloc[stop_rows])], verbose=False)
    n_trees = model.best_iteration + 1

    # 2) refit on ALL training months of the fold with that number of trees and score the validation months
    model = XGBRegressor(**FIXED_PARAMS, **params, n_estimators=n_trees, n_jobs=n_jobs)
    model.fit(X.iloc[train_rows], y.iloc[train_rows])
    mae = mean_absolute_error(y.iloc[val_rows], model.predict(X.iloc[val_rows]))
    return mae, n_trees


def make_objective(X, y, cv):
    months = X["MonthIdx"].to_numpy()
    cores = os.cpu_count()
    if cores is None:   # the number of cores could not be read
        cores = 1
    fold_threads = max(1, cores // len(cv))   # the folds of one trial share the CPU threads

    def objective(trial):
        params = {
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.2, log=True),
            "max_depth": trial.suggest_int("max_depth", 2, 12),
            "min_child_weight": trial.suggest_float("min_child_weight", 1, 100, log=True),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.2, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.01, 500, log=True),
        }
        # folds run at the same time in threads (XGBoost releases the GIL while training);
        # deep trees need far more memory, so those trials run their folds one after another
        if params["max_depth"] > 8:
            n_parallel = 1
            threads = -1
        else:
            n_parallel = len(cv)
            threads = fold_threads
        with ThreadPoolExecutor(max_workers=n_parallel) as pool:
            jobs = []
            for train_rows, val_rows in cv:
                jobs.append(pool.submit(score_fold, X, y, months, params, train_rows, val_rows, threads))
            maes = []
            trees = []
            for job in jobs:
                mae, n_trees = job.result()   # waits for that fold to finish
                maes.append(mae)
                trees.append(n_trees)
        trial.set_user_attr("n_estimators", int(np.mean(trees)))   # the final model uses the average over folds
        return float(np.mean(maes))

    return objective


def train():
    dirs = output_dirs(NAME)
    image_dir = dirs[2]
    X_train, X_test, y_train, y_test = load_data()
    X_train, X_test = prepare(X_train, X_test)
    print(f"{X_train.shape[1]} columns:", list(X_train.columns))

    cv = make_cv(X_train["MonthIdx"])
    evaluate_regressor, results_log, fitted_models = make_evaluator(n_jobs=1, image_dir=image_dir)

    baseline = XGBRegressor(**FIXED_PARAMS, **BASELINE_PARAMS)
    evaluate_regressor("XGBoost (Baseline)", baseline, X_train, y_train, X_test, y_test, cv)

    study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=SEED))
    # trial 0 = the baseline settings, so the best trial is at least as good as the baseline on CV MAE
    first_trial = {}
    for key, value in BASELINE_PARAMS.items():
        if key != "n_estimators":
            first_trial[key] = value
    study.enqueue_trial(first_trial)
    start = time.perf_counter()
    study.optimize(make_objective(X_train, y_train, cv), n_trials=N_TRIALS)
    search_time = time.perf_counter() - start

    best_params = dict(study.best_params)
    best_params["n_estimators"] = study.best_trial.user_attrs["n_estimators"]
    print(f"Best trial CV MAE: {study.best_value:.3f} € | best configuration: {best_params}")

    # scored like the baseline (cross_validate with a fixed number of trees), so the two CV MAEs are comparable
    tuned = XGBRegressor(**FIXED_PARAMS, **best_params)
    evaluate_regressor("XGBoost (Tuned)", tuned, X_train, y_train, X_test, y_test, cv)

    gain = pd.Series(tuned.get_booster().get_score(importance_type="gain"))
    plot_feature_importance(gain / gain.sum(), "Tuned XGBoost", "Share of gain",
                            image_dir / "xgboost_feature_importance.png")

    best_config = {
        "random_state": SEED,   # replaces config.yaml's value in the saved file
        "search_method": f"Optuna TPE, {N_TRIALS} trials (trial 0 = baseline settings); "
                         "trees per trial chosen by early stopping on the last training month",
        "optimization_metric": "mean CV MAE (EUR) on the shared time folds",
        "fixed_params": FIXED_PARAMS,
        "search_space": SEARCH_SPACE,
        "best_params": best_params,
        "best_cv_mae": round(study.best_value, 3),
        "search_time_s": round(search_time, 1),
        "models": {
            "XGBoost (Baseline)": {"params": BASELINE_PARAMS, "dropped": DROP},
            "XGBoost (Tuned)": {"best_params": best_params},
        },
    }
    return save_results("xgboost", "XGBoost", dirs, results_log, fitted_models, best_config, MODEL_FILES,
                        study.trials_dataframe())
