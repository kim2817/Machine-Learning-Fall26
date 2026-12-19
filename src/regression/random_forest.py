"""Random Forest: baseline and tuned, converted from Regression/RandomForest/*.ipynb.

- Columns: every column of train.csv except ArrivalDateYear (MonthIdx carries the year and the trend).
- Encoding (inside the saved pipeline, so it takes raw rows): months become 1 - 12 (calendar order),
  every other text column one code per category (label encoding, fitted on train).
- Target: the forest is fitted on Box-Cox(ADR); TransformedTargetRegressor turns its predictions back into euros.
- Baseline: sklearn defaults (100 trees grown all the way down).
- Tuning: RandomizedSearchCV, 30 of the 600 combinations, on the shared time folds, chosen by CV MAE.
"""
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OrdinalEncoder, PowerTransformer

from src.regression.common import (RANDOM_STATE, best_params_of, load_data, make_cv, make_evaluator, output_dirs,
                                   plot_feature_importance, save_results)

NAME = "RandomForest"
MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]
DROP = ["ArrivalDateYear"]
N_ITER = 30
PARAM_GRID = {
    "regressor__model__n_estimators": [100, 200, 300, 500],         # number of trees
    "regressor__model__max_depth": [None, 10, 15, 20, 30],          # None = grow until the leaves are pure
    "regressor__model__min_samples_leaf": [1, 2, 5, 10, 20, 50],    # bigger leaves = smoother, less overfitting
    "regressor__model__max_features": [0.2, 0.3, 0.5, 0.7, 1.0],    # share of the columns tried at each split
}
MODEL_FILES = {"Random Forest (Baseline)": "rf_baseline.joblib", "Random Forest (Tuned)": "rf_tuned.joblib"}


def month_to_number(frame):
    """ArrivalDateMonth column -> January = 1 ... December = 12, so neighbouring months are close for the trees."""
    numbers = []
    for month in frame["ArrivalDateMonth"]:
        numbers.append(MONTHS.index(month) + 1)
    return pd.DataFrame({"ArrivalDateMonth": numbers})


def make_model(forest, text_cols):
    """months to numbers + label-encode the other text columns -> forest, fitted on Box-Cox(ADR), predicting euros."""
    prep = ColumnTransformer([
        ("month", FunctionTransformer(month_to_number, feature_names_out="one-to-one"), ["ArrivalDateMonth"]),
        ("codes", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), text_cols),
    ], remainder="passthrough", verbose_feature_names_out=False)
    pipe = Pipeline([("prep", prep), ("model", forest)])
    # Box-Cox lambda is fitted on the rows passed to fit(): the training months, or each CV fold's training part
    return TransformedTargetRegressor(regressor=pipe,
                                      transformer=PowerTransformer(method="box-cox", standardize=False))


def train():
    dirs = output_dirs(NAME)
    image_dir = dirs[2]
    X_train, X_test, y_train, y_test = load_data()
    X_train = X_train.drop(columns=DROP)
    X_test = X_test.drop(columns=DROP)

    text_cols = []   # every text column except the month, which has its own step
    for col in X_train.select_dtypes(exclude="number").columns:
        if col != "ArrivalDateMonth":
            text_cols.append(col)

    cv = make_cv(X_train["MonthIdx"])
    evaluate_regressor, results_log, fitted_models = make_evaluator(image_dir=image_dir)

    baseline = make_model(RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=-1), text_cols)
    evaluate_regressor("Random Forest (Baseline)", baseline, X_train, y_train, X_test, y_test, cv)

    # the search runs folds in parallel, so each forest uses one core
    tune_model = make_model(RandomForestRegressor(random_state=RANDOM_STATE, n_jobs=1), text_cols)
    search = RandomizedSearchCV(tune_model, PARAM_GRID, n_iter=N_ITER, scoring="neg_mean_absolute_error",
                                cv=cv, n_jobs=-1, random_state=RANDOM_STATE, verbose=1)
    search.fit(X_train, y_train)   # training months only
    print("Best params:", search.best_params_, f"CV MAE: {-search.best_score_:.3f} €")
    tuned = search.best_estimator_
    tuned.set_params(regressor__model__n_jobs=-1)   # the final fit can use every core
    evaluate_regressor("Random Forest (Tuned)", tuned, X_train, y_train, X_test, y_test, cv)

    forest = tuned.regressor_.named_steps["model"]
    names = tuned.regressor_.named_steps["prep"].get_feature_names_out()
    plot_feature_importance(pd.Series(forest.feature_importances_, index=names), "Tuned Random Forest",
                            "Impurity importance", image_dir / "rf_feature_importance.png")

    search_space = {}
    for key, values in PARAM_GRID.items():
        search_space[key.split("__")[-1]] = values
    best_params = best_params_of(search)
    best_config = {
        "search_method": f"RandomizedSearchCV, {N_ITER} of 600 combinations",
        "optimization_metric": "mean CV MAE (EUR)",
        "search_space": search_space,
        "best_params": best_params,
        "best_cv_mae": round(-search.best_score_, 3),
        "models": {
            "Random Forest (Baseline)": {"regressor": "RandomForestRegressor", "params": "sklearn defaults",
                                         "dropped": DROP},
            "Random Forest (Tuned)": {"best_params": best_params},
        },
    }
    cv_results = pd.DataFrame(search.cv_results_)
    return save_results("rf", "Random Forest", dirs, results_log, fitted_models, best_config, MODEL_FILES,
                        cv_results)
