"""XGBoost: baseline and tuned (converted from Classifier/Model_Code/train_xgboost.ipynb).

Named xgboost_model.py so it does not shadow the xgboost library.
The device (cuda / cpu) is set in config.yaml (classification.xgboost_device).
Tuning: GridSearchCV over PARAM_GRID (32 combinations by default), optimizing accuracy on the training set only.
The search runs one fit at a time because the GPU is shared.
Each model can be trained on its own: train(["xgboost_tuned"]).
"""
from sklearn.base import clone
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.classification.common import (RANDOM_STATE, XGBOOST_DEVICE, chosen, direct_info, load_data, make_cv, make_evaluator,
                                       make_preprocess, output_dirs, plot_feature_importance, save_feature_schema,
                                       save_results, search_info, split_data)

NAME = "XGBoost"
MODEL_FILES = {"XGBoost (Baseline)": "xgboost_baseline.joblib", "XGBoost (Tuned)": "xgboost_tuned.joblib"}
PARAM_GRID = {
    "clf__n_estimators": [200, 400],
    "clf__max_depth": [None, 15, 25, 35],
    "clf__learning_rate": [0.05, 0.1],
    "clf__subsample": [0.8],
    "clf__colsample_bytree": [0.8],
    "clf__scale_pos_weight": [1.0, "balanced"],   # 1 = no reweighting, "balanced" = negatives / positives of the training set
}
TUNED_BY = {"XGBoost (Tuned)": ["PARAM_GRID"]}   # search settings each model uses


def make_classifier():
    return XGBClassifier(tree_method="hist", eval_metric="logloss", random_state=RANDOM_STATE, device=XGBOOST_DEVICE)


def train(variants=None, fixed=None):
    """variants: ids of the models to train (None = all). fixed: {model name: {pipeline param: value}} trains that
    tuned model on exactly these hyperparameters instead of searching ("balanced" scale_pos_weight allowed)."""
    todo, fixed = chosen(MODEL_FILES, variants), fixed or {}
    dirs = output_dirs(NAME)
    image_dir = dirs[2]
    _, X, y, numeric, categorical = load_data()
    X_train, X_test, y_train, y_test = split_data(X, y)
    cv = make_cv()
    preprocess = make_preprocess(numeric, categorical)
    evaluate_classifier, results_log, fitted_models = make_evaluator(n_jobs=-2, image_dir=image_dir)
    searches, models_info = {}, {}

    if "XGBoost (Baseline)" in todo:
        baseline = Pipeline([("prep", clone(preprocess)), ("clf", make_classifier())])
        evaluate_classifier("XGBoost (Baseline)", baseline, X_train, y_train, X_test, y_test, cv)
        models_info["XGBoost (Baseline)"] = {"classifier": "XGBClassifier", "tree_method": "hist",
                                             "eval_metric": "logloss", "device": XGBOOST_DEVICE}

    neg_pos_ratio = float((y_train == 0).sum() / (y_train == 1).sum())   # from the training set only
    if "XGBoost (Tuned)" in fixed and "XGBoost (Tuned)" in todo:
        params = dict(fixed["XGBoost (Tuned)"])
        if params.get("clf__scale_pos_weight") == "balanced":
            params["clf__scale_pos_weight"] = round(neg_pos_ratio, 2)
        tuned = Pipeline([("prep", clone(preprocess)), ("clf", make_classifier())]).set_params(**params)
        evaluate_classifier("XGBoost (Tuned)", tuned, X_train, y_train, X_test, y_test, cv)
        plot_feature_importance(tuned, "Tuned XGBoost", "Gain Importance", image_dir / "xgboost_feature_importance.png")
        models_info["XGBoost (Tuned)"] = direct_info(params)
    elif "XGBoost (Tuned)" in todo:
        param_grid = dict(PARAM_GRID)
        param_grid["clf__scale_pos_weight"] = [round(neg_pos_ratio, 2) if v == "balanced" else v
                                               for v in PARAM_GRID.get("clf__scale_pos_weight", [1.0])]
        search = GridSearchCV(Pipeline([("prep", clone(preprocess)), ("clf", make_classifier())]), param_grid,
                              scoring="accuracy", cv=cv, refit=True)
        search.fit(X_train, y_train)
        print("Best XGBoost params:", search.best_params_)
        print(f"Best CV accuracy: {search.best_score_:.4f}\n")
        tuned = search.best_estimator_
        evaluate_classifier("XGBoost (Tuned)", tuned, X_train, y_train, X_test, y_test, cv)
        plot_feature_importance(tuned, "Tuned XGBoost", "Gain Importance", image_dir / "xgboost_feature_importance.png")
        searches["xgboost_tuned"] = search
        models_info["XGBoost (Tuned)"] = search_info(search, "xgboost_tuned", "GridSearchCV", param_grid)

    save_feature_schema(X, categorical)
    return save_results("xgboost", "XGBoost", dirs, results_log, fitted_models, X_test, y_test,
                        searches, models_info, MODEL_FILES)
