"""MLP (neural network): baseline, tuned, tuned decision threshold, and original vs PCA vs LDA features
(converted from Classifier/Model_Code/mlp_classifier_fixed.ipynb).

Each tuned model has its own search: the original features (PARAM_GRID), PCA (PARAM_GRID_PCA, which also searches
the share of variance kept) and LDA (PARAM_GRID_LDA, which also searches the LDA solver and shrinkage).
The threshold model reuses the best settings of the original-features search.
Each model can be trained on its own: train(["mlp_tuned_pca"]).
"""
from sklearn.base import clone
from sklearn.decomposition import PCA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.model_selection import RandomizedSearchCV, TunedThresholdClassifierCV
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline

from src.classification.common import (RANDOM_STATE, chosen, direct_info, load_data, make_cv, make_evaluator, make_preprocess,
                                       output_dirs, pca_cumulative_variance, plot_lda_projection, plot_pca_variance,
                                       save_feature_schema, save_results, search_info, split_data)

NAME = "MLP"
N_ITER = 40
PARAM_GRID = {
    "clf__hidden_layer_sizes": [(64,), (128,), (64, 32), (128, 64)],
    "clf__alpha": [1e-4, 1e-3, 1e-2],              # L2 regularization
    "clf__learning_rate_init": [1e-4, 3e-4, 1e-3],  # smaller rates are more stable with early stopping
    "clf__batch_size": [64, 256],
    "clf__activation": ["relu", "tanh"],
}
N_ITER_PCA = 40
PARAM_GRID_PCA = {
    "reduce__n_components": [0.90, 0.95, 0.99],    # share of the variance kept
    **PARAM_GRID,
}
N_ITER_LDA = 40
PARAM_GRID_LDA = [   # one discriminant (two classes); svd takes no shrinkage, eigen does
    {"reduce__solver": ["svd"], **PARAM_GRID},
    {"reduce__solver": ["eigen"], "reduce__shrinkage": ["auto", 0.1, 0.5], **PARAM_GRID},
]
MODEL_FILES = {   # mlp_tuned.joblib is the one for the app
    "MLP (Baseline)": "mlp_baseline.joblib",
    "MLP (Tuned)": "mlp_tuned.joblib",
    "MLP (Tuned + Threshold)": "mlp_tuned_threshold.joblib",
    "PCA + MLP (Tuned)": "mlp_tuned_pca.joblib",
    "LDA + MLP (Tuned)": "mlp_tuned_lda.joblib",
}
TUNED_BY = {   # search settings each model uses
    "MLP (Tuned)": ["PARAM_GRID", "N_ITER"],
    "MLP (Tuned + Threshold)": ["PARAM_GRID", "N_ITER"],
    "PCA + MLP (Tuned)": ["PARAM_GRID_PCA", "N_ITER_PCA"],
    "LDA + MLP (Tuned)": ["PARAM_GRID_LDA", "N_ITER_LDA"],
}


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

    def make_model(reducer=None, **mlp_params):
        """prep -> optional reducer (PCA / LDA) -> MLP"""
        steps = [("prep", clone(preprocess))]
        if reducer is not None:
            steps.append(("reduce", reducer))
        steps.append(("clf", MLPClassifier(max_iter=300, early_stopping=True,
                                           n_iter_no_change=20,   # 20 epochs without improvement so noise doesn't stop training early
                                           random_state=RANDOM_STATE, **mlp_params)))
        return Pipeline(steps)

    def search(estimator, grid, n_iter, search_name):
        randomized = RandomizedSearchCV(estimator, grid, n_iter=n_iter, scoring="accuracy", cv=cv, n_jobs=-1,
                                        random_state=RANDOM_STATE, verbose=1)
        randomized.fit(X_train, y_train)   # training set only
        print(f"Best {search_name} params:", randomized.best_params_, "CV accuracy:", round(randomized.best_score_, 4))
        searches[search_name] = randomized
        return randomized

    if "MLP (Baseline)" in todo:
        evaluate_classifier("MLP (Baseline)", make_model(), X_train, y_train, X_test, y_test, cv)
        models_info["MLP (Baseline)"] = {"params": "max_iter=300, early_stopping=True, n_iter_no_change=20, sklearn defaults otherwise"}

    for name in [n for n in ("MLP (Tuned)", "MLP (Tuned + Threshold)") if n in todo and n in fixed]:
        model = make_model().set_params(**fixed[name])   # no search: the hyperparameters given
        if name == "MLP (Tuned)":
            evaluate_classifier(name, model, X_train, y_train, X_test, y_test, cv)
            models_info[name] = direct_info(fixed[name])
        else:
            tuned_thr = evaluate_classifier(name, TunedThresholdClassifierCV(model, scoring="accuracy", cv=cv, n_jobs=-1),
                                            X_train, y_train, X_test, y_test, cv)
            models_info[name] = {**direct_info(fixed[name]), "best_threshold": float(tuned_thr.best_threshold_)}

    searched = [n for n in ("MLP (Tuned)", "MLP (Tuned + Threshold)") if n in todo and n not in fixed]
    if searched:   # the threshold model needs the tuned settings
        tuned = search(make_model(), PARAM_GRID, N_ITER, "mlp_tuned")
        info = search_info(tuned, "mlp_tuned", f"RandomizedSearchCV (n_iter={N_ITER})", PARAM_GRID)
        best_params = {name.replace("clf__", ""): value for name, value in tuned.best_params_.items()}
        if "MLP (Tuned)" in searched:
            evaluate_classifier("MLP (Tuned)", tuned.best_estimator_, X_train, y_train, X_test, y_test, cv)
            models_info["MLP (Tuned)"] = info
        if "MLP (Tuned + Threshold)" in searched:
            # decision threshold that maximizes accuracy in cross validation
            tuned_thr = evaluate_classifier("MLP (Tuned + Threshold)",
                                            TunedThresholdClassifierCV(make_model(**best_params), scoring="accuracy", cv=cv, n_jobs=-1),
                                            X_train, y_train, X_test, y_test, cv)
            print(f"Best threshold: {tuned_thr.best_threshold_:.3f}")
            models_info["MLP (Tuned + Threshold)"] = {**info, "best_threshold": float(tuned_thr.best_threshold_)}

    if "PCA + MLP (Tuned)" in todo:
        cum_var = pca_cumulative_variance(preprocess, X_train)
        plot_pca_variance(cum_var, [0.90, 0.95], image_dir / "mlp_pca_explained_variance.png")
    if "PCA + MLP (Tuned)" in todo and "PCA + MLP (Tuned)" in fixed:
        model = make_model(PCA(random_state=RANDOM_STATE)).set_params(**fixed["PCA + MLP (Tuned)"])
        evaluate_classifier("PCA + MLP (Tuned)", model, X_train, y_train, X_test, y_test, cv)
        models_info["PCA + MLP (Tuned)"] = {**direct_info(fixed["PCA + MLP (Tuned)"]),
                                            "pca_n_components": int(model.named_steps["reduce"].n_components_)}
    elif "PCA + MLP (Tuned)" in todo:
        pca = search(make_model(PCA(random_state=RANDOM_STATE)), PARAM_GRID_PCA, N_ITER_PCA, "pca_tuned")
        evaluate_classifier("PCA + MLP (Tuned)", pca.best_estimator_, X_train, y_train, X_test, y_test, cv)
        models_info["PCA + MLP (Tuned)"] = {
            **search_info(pca, "pca_tuned", f"RandomizedSearchCV (n_iter={N_ITER_PCA})", PARAM_GRID_PCA),
            "pca_n_components": int(pca.best_estimator_.named_steps["reduce"].n_components_)}

    if "LDA + MLP (Tuned)" in todo and "LDA + MLP (Tuned)" in fixed:
        model = make_model(LinearDiscriminantAnalysis(n_components=1)).set_params(**fixed["LDA + MLP (Tuned)"])
        evaluate_classifier("LDA + MLP (Tuned)", model, X_train, y_train, X_test, y_test, cv)
        models_info["LDA + MLP (Tuned)"] = {**direct_info(fixed["LDA + MLP (Tuned)"]), "lda_n_components": 1}
    elif "LDA + MLP (Tuned)" in todo:
        lda = search(make_model(LinearDiscriminantAnalysis(n_components=1)), PARAM_GRID_LDA, N_ITER_LDA, "lda_tuned")
        evaluate_classifier("LDA + MLP (Tuned)", lda.best_estimator_, X_train, y_train, X_test, y_test, cv)
        models_info["LDA + MLP (Tuned)"] = {
            **search_info(lda, "lda_tuned", f"RandomizedSearchCV (n_iter={N_ITER_LDA})", PARAM_GRID_LDA),
            "lda_n_components": 1}
    if "LDA + MLP (Tuned)" in todo:
        plot_lda_projection(fitted_models["LDA + MLP (Tuned)"], X_train, y_train, image_dir / "mlp_lda_projection.png")

    save_feature_schema(X, categorical)
    return save_results("mlp", "MLP", dirs, results_log, fitted_models, X_test, y_test,
                        searches, models_info, MODEL_FILES)
