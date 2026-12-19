"""Linear Regression (baseline) and Ridge (tuned), converted from Regression/LinearRegression/*.ipynb.

- Columns: the ones kept by LinearRegression/preprocess.ipynb (weak, redundant and low-contrast predictors dropped there).
- Training rows: July - August 2015 dropped (first two months, unlike the rest, see preprocess.ipynb).
- Target: the model is fitted on Box-Cox(ADR); TransformedTargetRegressor turns its predictions back into euros.
- Tuning: Ridge alpha, grid search on the shared time folds, chosen by CV MAE
  (the notebook used one 80/20 split and R²; the scripts follow the shared protocol of every model).
"""
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PowerTransformer, StandardScaler

from src.regression.common import (best_params_of, load_data, make_cv, make_evaluator, output_dirs,
                                   plot_feature_importance, save_results)

NAME = "LinearRegression"
NUMERIC = ["LeadTime", "Adults", "Children", "OnBooks", "MonthIdx"]
CATEGORICAL = ["ArrivalDateMonth", "BookedMonth", "BookedWeekday", "Meal", "Country", "ReservedRoomType",
               "Agent", "CustomerType"]
FIRST_MONTH = 2   # MonthIdx 0 and 1 = July and August 2015, dropped from training
PARAM_GRID = {"regressor__model__alpha": [0.01, 0.1, 1, 10, 100, 1000]}
MODEL_FILES = {"Linear Regression (Baseline)": "linear_baseline.joblib", "Ridge (Tuned)": "ridge_tuned.joblib"}


def make_model(regressor):
    """scale numbers + one-hot categories -> regressor, fitted on Box-Cox(ADR), predicting euros."""
    prep = ColumnTransformer([
        ("num", StandardScaler(), NUMERIC),   # Ridge penalizes every coefficient the same, so they need one scale
        ("cat", OneHotEncoder(drop="first",                # first category = baseline, as in preprocess.ipynb
                              handle_unknown="ignore",     # an unseen category is treated like the baseline
                              sparse_output=False), CATEGORICAL),
    ], verbose_feature_names_out=False)
    pipe = Pipeline([("prep", prep), ("model", regressor)])
    # Box-Cox lambda is fitted on the rows passed to fit(): the training months, or each CV fold's training part
    return TransformedTargetRegressor(regressor=pipe,
                                      transformer=PowerTransformer(method="box-cox", standardize=False))


def train():
    dirs = output_dirs(NAME)
    image_dir = dirs[2]
    X_train, X_test, y_train, y_test = load_data()

    keep = X_train["MonthIdx"] >= FIRST_MONTH
    X_train = X_train.loc[keep].reset_index(drop=True)
    y_train = y_train.loc[keep].reset_index(drop=True)
    print(f"dropped July - August 2015: {(~keep).sum()} training rows")

    cv = make_cv(X_train["MonthIdx"])
    evaluate_regressor, results_log, fitted_models = make_evaluator(image_dir=image_dir)

    evaluate_regressor("Linear Regression (Baseline)", make_model(LinearRegression()),
                       X_train, y_train, X_test, y_test, cv)

    search = GridSearchCV(make_model(Ridge()), PARAM_GRID, scoring="neg_mean_absolute_error", cv=cv, n_jobs=-1)
    search.fit(X_train, y_train)   # training months only
    print("Best Ridge params:", search.best_params_, f"CV MAE: {-search.best_score_:.3f} €")
    tuned = evaluate_regressor("Ridge (Tuned)", search.best_estimator_, X_train, y_train, X_test, y_test, cv)

    # coefficients on the Box-Cox scale, numbers per standard deviation: size = how much the column moves the price
    model = tuned.regressor_.named_steps["model"]
    names = tuned.regressor_.named_steps["prep"].get_feature_names_out()
    coefficients = pd.Series(model.coef_, index=names)
    plot_feature_importance(coefficients.abs(), "Ridge (Tuned)", "|coefficient| (Box-Cox scale)",
                            image_dir / "ridge_coefficients.png")

    best_params = best_params_of(search)
    best_config = {
        "search_method": "GridSearchCV",
        "optimization_metric": "mean CV MAE (EUR)",
        "search_space": {"alpha": PARAM_GRID["regressor__model__alpha"]},
        "best_params": {"model": "Ridge", **best_params},
        "best_cv_mae": round(-search.best_score_, 3),
        "models": {
            "Linear Regression (Baseline)": {"regressor": "LinearRegression", "numeric": NUMERIC,
                                             "categorical": CATEGORICAL, "training_months": "MonthIdx >= 2"},
            "Ridge (Tuned)": {"best_params": best_params},
        },
    }
    cv_results = pd.DataFrame(search.cv_results_)
    return save_results("linear", "Linear Regression", dirs, results_log, fitted_models, best_config, MODEL_FILES,
                        cv_results)
