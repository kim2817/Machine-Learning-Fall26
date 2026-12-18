"""Random Forest: baseline and tuned (converted from Classifier/Model_Code/random_forest_classifierdoubleA.ipynb).

Baseline: sklearn defaults (100 trees grown all the way down).
Tuning: RandomizedSearchCV, 30 random combinations of the 144 in the grid (a full grid x 5 folds is
too slow for a forest), optimizing accuracy on the training set only.
"""
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import RandomizedSearchCV
from sklearn.pipeline import Pipeline

from src.classification.common import (RANDOM_STATE, best_params_of, load_data, make_cv, make_evaluator,
                                       make_preprocess, output_dirs, plot_feature_importance, save_feature_schema,
                                       save_results, split_data)

NAME = "RandomForest"
N_ITER = 30
PARAM_GRID = {
    "clf__n_estimators": [200, 400],                 # number of trees
    "clf__max_depth": [None, 15, 25, 35],            # None = grow until leaves are pure (overfits more)
    "clf__min_samples_leaf": [1, 2, 5],              # bigger leaves = smoother trees, less overfitting
    "clf__max_features": ["sqrt", 0.3, 0.5],         # features tried at each split
    "clf__class_weight": [None, "balanced"],         # balanced gives the smaller class more weight
}
MODEL_FILES = {"Random Forest (Baseline)": "rf_baseline.joblib", "Random Forest (Tuned)": "rf_tuned.joblib"}


def train():
    dirs = output_dirs(NAME)
    image_dir = dirs[2]
    _, X, y, numeric, categorical = load_data()
    X_train, X_test, y_train, y_test = split_data(X, y)
    cv = make_cv()
    preprocess = make_preprocess(numeric, categorical)
    evaluate_classifier, results_log, fitted_models = make_evaluator(image_dir=image_dir)

    baseline = Pipeline([("prep", clone(preprocess)), ("clf", RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=-1))])
    evaluate_classifier("Random Forest (Baseline)", baseline, X_train, y_train, X_test, y_test, cv)

    tune_pipe = Pipeline([("prep", clone(preprocess)),
                          ("clf", RandomForestClassifier(random_state=RANDOM_STATE, n_jobs=1))])   # the search runs folds in parallel
    search = RandomizedSearchCV(tune_pipe, PARAM_GRID, n_iter=N_ITER, scoring="accuracy", cv=cv, n_jobs=-1,
                                random_state=RANDOM_STATE, verbose=1)
    search.fit(X_train, y_train)   # training set only
    print("Best params:", search.best_params_, "CV accuracy:", round(search.best_score_, 4))
    tuned = search.best_estimator_   # already refit on the whole training set
    evaluate_classifier("Random Forest (Tuned)", tuned, X_train, y_train, X_test, y_test, cv)

    plot_feature_importance(tuned, "Tuned Random Forest", "Impurity Importance", image_dir / "rf_feature_importance.png")
    save_feature_schema(X, categorical)
    best_params = best_params_of(search)
    best_config = {
        "search_method": f"RandomizedSearchCV (n_iter={N_ITER})",
        "optimization_metric": "accuracy",
        "search_space": PARAM_GRID,
        "best_params": best_params,
        "best_cv_accuracy": float(search.best_score_),
        "models": {
            "Random Forest (Baseline)": {"classifier": "RandomForestClassifier", "params": "sklearn defaults"},
            "Random Forest (Tuned)": {"best_params": best_params},
        },
    }
    # compressed because full-depth forests make huge files
    return save_results("rf", "Random Forest", dirs, results_log, fitted_models, X_test, y_test,
                        {"rf_tuned": search}, best_config, MODEL_FILES, compress=3)
