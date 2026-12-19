"""Logistic Regression: baseline, tuned, and original vs PCA vs LDA features
(converted from Classifier/Model_Code/train_logreg.ipynb).

Six models, all evaluated with the shared split, folds and metrics:
  LR (Baseline / Tuned), PCA + LR (Baseline / Tuned), LDA + LR (Baseline / Tuned).
The PCA and LDA versions tune the reducer's settings together with the classifier.
Each model can be trained on its own: train(["logreg_pca_tuned"]).
"""
import matplotlib.pyplot as plt
import numpy as np
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline

from src.classification.common import (RANDOM_STATE, chosen, direct_info, load_data, make_cv, make_evaluator, make_preprocess,
                                       output_dirs, pca_cumulative_variance, plot_lda_projection, plot_pca_variance,
                                       save_feature_schema, save_results, search_info, split_data)
from src.evaluation.plots import save_fig

NAME = "LogReg"

PARAM_GRID_LR = [
    {   # L2 penalty: penalizes the sum of squared coefficients
        "clf__solver": ["lbfgs"],
        "clf__l1_ratio": [0.0],
        "clf__C": [0.01, 0.1, 1.0, 10.0],
        "clf__class_weight": [None, "balanced"],
    },
    {   # elastic net / L1 penalty: penalizes the sum of absolute values of the coefficients
        "clf__solver": ["saga"],
        "clf__l1_ratio": [0.5, 1.0],
        "clf__C": [0.1, 1.0, 5.0],
        "clf__class_weight": [None, "balanced"],
    },
]
PARAM_GRID_PCA = {
    "reduce__n_components": [0.80, 0.90, 0.95],
    "clf__C": [0.01, 0.1, 1.0, 10.0],
    "clf__class_weight": [None, "balanced"],
}
PARAM_GRID_LDA = [
    {
        "reduce__solver": ["svd"],
        "reduce__shrinkage": [None],
        "clf__C": [0.01, 0.1, 1.0, 10.0],
        "clf__class_weight": [None, "balanced"],
    },
    {
        "reduce__solver": ["eigen"],
        "reduce__shrinkage": ["auto", 0.1, 0.5],
        "clf__C": [0.01, 0.1, 1.0, 10.0],
        "clf__class_weight": [None, "balanced"],
    },
]
MODEL_FILES = {
    "LR (Baseline)": "logreg_baseline.joblib",
    "LR (Tuned)": "logreg_tuned.joblib",
    "PCA + LR (Baseline)": "logreg_pca_baseline.joblib",
    "PCA + LR (Tuned)": "logreg_pca_tuned.joblib",
    "LDA + LR (Baseline)": "logreg_lda_baseline.joblib",
    "LDA + LR (Tuned)": "logreg_lda_tuned.joblib",
}
TUNED_BY = {   # search settings each model uses
    "LR (Tuned)": ["PARAM_GRID_LR"],
    "PCA + LR (Tuned)": ["PARAM_GRID_PCA"],
    "LDA + LR (Tuned)": ["PARAM_GRID_LDA"],
}


def plot_coefficients(model, path, top=10):
    """The 10 most negative and 10 most positive coefficients (log-odds) of the baseline."""
    feature_names = model.named_steps["prep"].get_feature_names_out()
    coefficients = model.named_steps["clf"].coef_[0]
    selected = np.concatenate((np.argsort(coefficients)[:top], np.argsort(coefficients)[-top:]))
    selected = selected[np.argsort(coefficients[selected])]
    fig, ax = plt.subplots(figsize=(10, 7))
    ax.barh(feature_names[selected], coefficients[selected],
            color=["forestgreen" if v < 0 else "firebrick" for v in coefficients[selected]])
    ax.set_xlabel("Coefficient (log-odds)")
    ax.set_title(f"Top {top} negative and positive coefficients")
    save_fig(path, fig)


def train(variants=None, fixed=None):
    """variants: ids of the models to train (None = all). fixed: {model name: {pipeline param: value}} trains that
    tuned model on exactly these hyperparameters instead of searching."""
    todo, fixed = chosen(MODEL_FILES, variants), fixed or {}
    dirs = output_dirs(NAME)
    image_dir = dirs[2]
    _, X, y, numeric, categorical = load_data()
    X_train, X_test, y_train, y_test = split_data(X, y)
    cv = make_cv()
    preprocess = make_preprocess(numeric, categorical)
    evaluate_classifier, results_log, fitted_models = make_evaluator(image_dir=image_dir)
    searches, models_info = {}, {}

    def make_model(reducer=None, **lr_params):
        """prep -> optional reducer (PCA / LDA) -> LogisticRegression"""
        steps = [("prep", clone(preprocess))]
        if reducer is not None:
            steps.append(("reduce", reducer))
        steps.append(("clf", LogisticRegression(max_iter=3000, random_state=RANDOM_STATE, **lr_params)))
        return Pipeline(steps)

    def tune(name, estimator, grid, search_name):
        if name in fixed:   # no search: the hyperparameters given
            evaluate_classifier(name, estimator.set_params(**fixed[name]), X_train, y_train, X_test, y_test, cv)
            models_info[name] = direct_info(fixed[name])
            return
        grid_search = GridSearchCV(estimator, grid, scoring="accuracy", cv=cv, n_jobs=-1, refit=True)
        grid_search.fit(X_train, y_train)   # training set only
        print(f"Best {name} params:", grid_search.best_params_)
        print(f"Best CV accuracy: {grid_search.best_score_:.4f}\n")
        evaluate_classifier(name, grid_search.best_estimator_, X_train, y_train, X_test, y_test, cv)
        searches[search_name] = grid_search
        models_info[name] = search_info(grid_search, search_name, "GridSearchCV", grid)

    # original features
    if "LR (Baseline)" in todo:
        evaluate_classifier("LR (Baseline)", make_model(), X_train, y_train, X_test, y_test, cv)
        models_info["LR (Baseline)"] = {"params": "LogisticRegression(max_iter=3000), sklearn defaults otherwise"}
        plot_coefficients(fitted_models["LR (Baseline)"], image_dir / "logreg_coefficients_base.png")
    if "LR (Tuned)" in todo:
        tune("LR (Tuned)", make_model(), PARAM_GRID_LR, "logreg_tuned")

    # PCA: baseline keeps 95% of the variance, tuning also searches the variance kept
    if {"PCA + LR (Baseline)", "PCA + LR (Tuned)"} & set(todo):
        cum_var = pca_cumulative_variance(preprocess, X_train)
        plot_pca_variance(cum_var, [0.90, 0.95], image_dir / "logreg_pca_explained_variance.png")
    if "PCA + LR (Baseline)" in todo:
        evaluate_classifier("PCA + LR (Baseline)", make_model(PCA(n_components=0.95, random_state=RANDOM_STATE)),
                            X_train, y_train, X_test, y_test, cv)
        models_info["PCA + LR (Baseline)"] = {"pca_n_components": 0.95}
    if "PCA + LR (Tuned)" in todo:
        tune("PCA + LR (Tuned)", make_model(PCA(random_state=RANDOM_STATE)), PARAM_GRID_PCA, "pca_tuned")

    # LDA: a single discriminant (two classes), tuning also searches the solver and shrinkage
    if "LDA + LR (Baseline)" in todo:
        evaluate_classifier("LDA + LR (Baseline)", make_model(LinearDiscriminantAnalysis(n_components=1, solver="svd")),
                            X_train, y_train, X_test, y_test, cv)
        models_info["LDA + LR (Baseline)"] = {"lda_n_components": 1, "lda_solver": "svd"}
    if "LDA + LR (Tuned)" in todo:
        tune("LDA + LR (Tuned)", make_model(LinearDiscriminantAnalysis(n_components=1)), PARAM_GRID_LDA, "lda_tuned")
        models_info["LDA + LR (Tuned)"]["lda_n_components"] = 1
        plot_lda_projection(fitted_models["LDA + LR (Tuned)"], X_train, y_train, image_dir / "logreg_lda_projection.png")

    save_feature_schema(X, categorical)
    return save_results("logreg", "Logistic Regression", dirs, results_log, fitted_models, X_test, y_test,
                        searches, models_info, MODEL_FILES)
