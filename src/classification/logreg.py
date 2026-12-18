"""Logistic Regression: baseline, tuned, and original vs PCA vs LDA features
(converted from Classifier/Model_Code/train_logreg.ipynb).

Six models, all evaluated with the shared split, folds and metrics:
  LR (Baseline / Tuned), PCA + LR (Baseline / Tuned), LDA + LR (Baseline / Tuned).
The PCA and LDA versions tune the reducer's settings together with the classifier.
"""
import matplotlib.pyplot as plt
import numpy as np
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline

from src.classification.common import (RANDOM_STATE, best_params_of, load_data, make_cv, make_evaluator,
                                       make_preprocess, output_dirs, pca_cumulative_variance, plot_lda_projection,
                                       plot_pca_variance, save_feature_schema, save_results, split_data)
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


def train():
    dirs = output_dirs(NAME)
    image_dir = dirs[2]
    _, X, y, numeric, categorical = load_data()
    X_train, X_test, y_train, y_test = split_data(X, y)
    cv = make_cv()
    preprocess = make_preprocess(numeric, categorical)
    evaluate_classifier, results_log, fitted_models = make_evaluator(image_dir=image_dir)

    def make_model(reducer=None, **lr_params):
        """prep -> optional reducer (PCA / LDA) -> LogisticRegression"""
        steps = [("prep", clone(preprocess))]
        if reducer is not None:
            steps.append(("reduce", reducer))
        steps.append(("clf", LogisticRegression(max_iter=3000, random_state=RANDOM_STATE, **lr_params)))
        return Pipeline(steps)

    def search(estimator, grid, label):
        grid_search = GridSearchCV(estimator, grid, scoring="accuracy", cv=cv, n_jobs=-1, refit=True)
        grid_search.fit(X_train, y_train)   # training set only
        print(f"Best {label} params:", grid_search.best_params_)
        print(f"Best CV accuracy: {grid_search.best_score_:.4f}\n")
        return grid_search

    # original features
    evaluate_classifier("LR (Baseline)", make_model(), X_train, y_train, X_test, y_test, cv)
    grid_lr = search(make_model(), PARAM_GRID_LR, "LR")
    evaluate_classifier("LR (Tuned)", grid_lr.best_estimator_, X_train, y_train, X_test, y_test, cv)

    # PCA: baseline keeps 95% of the variance, tuning also searches the variance kept
    cum_var = pca_cumulative_variance(preprocess, X_train)
    plot_pca_variance(cum_var, [0.90, 0.95], image_dir / "logreg_pca_explained_variance.png")
    evaluate_classifier("PCA + LR (Baseline)", make_model(PCA(n_components=0.95, random_state=RANDOM_STATE)),
                        X_train, y_train, X_test, y_test, cv)
    grid_pca = search(make_model(PCA(random_state=RANDOM_STATE)), PARAM_GRID_PCA, "PCA + LR")
    evaluate_classifier("PCA + LR (Tuned)", grid_pca.best_estimator_, X_train, y_train, X_test, y_test, cv)

    # LDA: a single discriminant (two classes), tuning also searches the solver and shrinkage
    evaluate_classifier("LDA + LR (Baseline)", make_model(LinearDiscriminantAnalysis(n_components=1, solver="svd")),
                        X_train, y_train, X_test, y_test, cv)
    grid_lda = search(make_model(LinearDiscriminantAnalysis(n_components=1)), PARAM_GRID_LDA, "LDA + LR")
    evaluate_classifier("LDA + LR (Tuned)", grid_lda.best_estimator_, X_train, y_train, X_test, y_test, cv)
    plot_lda_projection(fitted_models["LDA + LR (Tuned)"], X_train, y_train, image_dir / "logreg_lda_projection.png")

    plot_coefficients(fitted_models["LR (Baseline)"], image_dir / "logreg_coefficients_base.png")
    save_feature_schema(X, categorical)
    best_config = {
        "search_method": "GridSearchCV",
        "optimization_metric": "accuracy",
        "models": {
            "LR (Baseline)": {"params": "LogisticRegression(max_iter=3000), sklearn defaults otherwise"},
            "LR (Tuned)": {"search_space": PARAM_GRID_LR, "best_params": best_params_of(grid_lr),
                           "best_cv_accuracy": float(grid_lr.best_score_)},
            "PCA + LR (Baseline)": {"pca_n_components": 0.95},
            "PCA + LR (Tuned)": {"search_space": PARAM_GRID_PCA, "best_params": best_params_of(grid_pca),
                                 "best_cv_accuracy": float(grid_pca.best_score_)},
            "LDA + LR (Baseline)": {"lda_n_components": 1, "lda_solver": "svd"},
            "LDA + LR (Tuned)": {"search_space": PARAM_GRID_LDA, "best_params": best_params_of(grid_lda),
                                 "best_cv_accuracy": float(grid_lda.best_score_)},
        },
    }
    return save_results("logreg", "Logistic Regression", dirs, results_log, fitted_models, X_test, y_test,
                        {"logreg_tuned": grid_lr, "pca_tuned": grid_pca, "lda_tuned": grid_lda},
                        best_config, MODEL_FILES)
