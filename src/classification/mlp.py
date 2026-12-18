"""MLP (neural network): baseline, tuned, tuned decision threshold, and original vs PCA vs LDA features
(converted from Classifier/Model_Code/mlp_classifier_fixed.ipynb).

One search on the original features; the PCA and LDA versions reuse those tuned settings and only
change the feature representation (an MLP search is too slow to repeat per representation).
"""
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import RandomizedSearchCV, TunedThresholdClassifierCV
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline

from src.classification.common import (RANDOM_STATE, best_params_of, load_data, make_cv, make_evaluator,
                                       make_preprocess, n_components_for, output_dirs, pca_cumulative_variance,
                                       plot_lda_projection, plot_pca_variance, save_feature_schema, save_results,
                                       split_data)

NAME = "MLP"
N_ITER = 40
PARAM_GRID = {
    "clf__hidden_layer_sizes": [(64,), (128,), (64, 32), (128, 64)],
    "clf__alpha": [1e-4, 1e-3, 1e-2],              # L2 regularization
    "clf__learning_rate_init": [1e-4, 3e-4, 1e-3],  # smaller rates are more stable with early stopping
    "clf__batch_size": [64, 256],
    "clf__activation": ["relu", "tanh"],
}
MODEL_FILES = {   # mlp_tuned.joblib is the one for the app
    "MLP (Baseline)": "mlp_baseline.joblib",
    "MLP (Tuned)": "mlp_tuned.joblib",
    "MLP (Tuned + Threshold)": "mlp_tuned_threshold.joblib",
    "PCA + MLP (Tuned)": "mlp_tuned_pca.joblib",
    "LDA + MLP (Tuned)": "mlp_tuned_lda.joblib",
}


def train():
    dirs = output_dirs(NAME)
    image_dir = dirs[2]
    _, X, y, numeric, categorical = load_data()
    X_train, X_test, y_train, y_test = split_data(X, y)
    cv = make_cv()
    preprocess = make_preprocess(numeric, categorical)
    evaluate_classifier, results_log, fitted_models = make_evaluator(image_dir=image_dir)

    def make_model(reducer=None, **mlp_params):
        """prep -> optional reducer (PCA / LDA) -> MLP"""
        steps = [("prep", clone(preprocess))]
        if reducer is not None:
            steps.append(("reduce", reducer))
        steps.append(("clf", MLPClassifier(max_iter=300, early_stopping=True,
                                           n_iter_no_change=20,   # 20 epochs without improvement so noise doesn't stop training early
                                           random_state=RANDOM_STATE, **mlp_params)))
        return Pipeline(steps)

    evaluate_classifier("MLP (Baseline)", make_model(), X_train, y_train, X_test, y_test, cv)

    search = RandomizedSearchCV(make_model(), PARAM_GRID, n_iter=N_ITER, scoring="accuracy", cv=cv, n_jobs=-1,
                                random_state=RANDOM_STATE, verbose=1)
    search.fit(X_train, y_train)   # training set only
    best_params = {name.replace("clf__", ""): value for name, value in search.best_params_.items()}
    print("Best params:", best_params, "CV accuracy:", round(search.best_score_, 4))
    evaluate_classifier("MLP (Tuned)", make_model(**best_params), X_train, y_train, X_test, y_test, cv)

    # decision threshold that maximizes accuracy in cross validation
    tuned_thr = evaluate_classifier("MLP (Tuned + Threshold)",
                                    TunedThresholdClassifierCV(make_model(**best_params), scoring="accuracy", cv=cv, n_jobs=-1),
                                    X_train, y_train, X_test, y_test, cv)
    best_threshold = float(tuned_thr.best_threshold_)
    print(f"Best threshold: {best_threshold:.3f}")

    # original vs PCA (95% of the variance) vs LDA (1 discriminant): only the features change
    cum_var = pca_cumulative_variance(preprocess, X_train)
    k = n_components_for(cum_var, 0.95)
    plot_pca_variance(cum_var, [0.95], image_dir / "mlp_pca_explained_variance.png")
    evaluate_classifier("PCA + MLP (Tuned)", make_model(PCA(n_components=k), **best_params),
                        X_train, y_train, X_test, y_test, cv)
    evaluate_classifier("LDA + MLP (Tuned)", make_model(LinearDiscriminantAnalysis(n_components=1), **best_params),
                        X_train, y_train, X_test, y_test, cv)
    plot_lda_projection(fitted_models["LDA + MLP (Tuned)"], X_train, y_train, image_dir / "mlp_lda_projection.png")

    save_feature_schema(X, categorical)
    best_config = {
        "search_method": f"RandomizedSearchCV (n_iter={N_ITER})",
        "optimization_metric": "accuracy",
        "search_space": PARAM_GRID,
        "best_params": best_params_of(search),
        "best_cv_accuracy": float(search.best_score_),
        "models": {
            "MLP (Baseline)": {"params": "max_iter=300, early_stopping=True, n_iter_no_change=20, sklearn defaults otherwise"},
            "MLP (Tuned)": {"best_params": best_params},
            "MLP (Tuned + Threshold)": {"best_threshold": best_threshold},
            "PCA + MLP (Tuned)": {"pca_n_components": k},
            "LDA + MLP (Tuned)": {"lda_n_components": 1},
        },
    }
    return save_results("mlp", "MLP", dirs, results_log, fitted_models, X_test, y_test,
                        {"mlp_tuned": search}, best_config, MODEL_FILES)
