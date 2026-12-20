import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# every model the app loads lives under artifacts/:
#   pretrained/  copies of the notebook models  (python main.py collect-pretrained)
#   trained/     models trained with main.py or the Train page (config.yaml paths.artifacts)
ARTIFACTS = ROOT / "artifacts"
PRETRAINED = ARTIFACTS / "pretrained"
TRAINED = ARTIFACTS / "trained"


def ensure_pretrained():
    """Create artifacts/pretrained the first time the app runs (e.g. after a fresh clone): copies of the notebook
    models, plus the Linear Regression and Random Forest regressors, which are fitted once (under a minute)."""
    if str(ROOT) not in sys.path:
        sys.path.append(str(ROOT))
    from src.pretrained import collect, fit_regression, regression_missing
    if not PRETRAINED.exists():
        collect(verbose=False)
    elif regression_missing():   # folder made before these two families were added
        fit_regression(verbose=False)


ensure_pretrained()

RAW_DATA = ROOT / "DatasetML.csv"
CLEAN_DATA = ROOT / "H2_cleaned.csv"
EDA_FIGS = ROOT / "figures"

# classification
CLF_DATA = ROOT / "Classifier/H2_Cleaned_classification.csv"
# family -> file prefix used in <results>/<family>/<prefix>_comparison.csv etc.
CLF_FAMILIES = {"LogReg": "logreg", "RandomForest": "rf", "XGBoost": "xgboost", "MLP": "mlp"}

# where each kind of output lives: (trained with main.py / the Train page, pretrained notebook run)
CLF_DIRS = {
    "models": (TRAINED / "classification", PRETRAINED / "classification"),
    "results": (ROOT / "outputs/tables/classification", ROOT / "Classifier/Results"),
    "images": (ROOT / "outputs/figures/classification", ROOT / "Classifier/Images"),
}


def clf_path(kind, family, filename):
    """One file of a model family: the app-trained version if that file was retrained, else the pretrained one."""
    new, old = CLF_DIRS[kind]
    path = new / family / filename
    return path if path.exists() else old / family / filename


def clf_schema():
    new = CLF_DIRS["models"][0] / "feature_schema.json"
    return new if new.exists() else CLF_DIRS["models"][1] / "feature_schema.json"


DEPLOYED_CLASSIFIER_FAMILY = "XGBoost"
DEPLOYED_CLASSIFIER_NAME = "XGBoost (Tuned)"


def deployed_classifier():
    return clf_path("models", DEPLOYED_CLASSIFIER_FAMILY, "xgboost_tuned.joblib")


CLF_SELECTION_RULE = ("highest mean 5-fold CV accuracy on the training set, the same metric the tuning optimized "
                      "(the test set was not used to choose)")

# regression
REG_DATA = ROOT / "src/regression/data"   # written by src/regression/preprocess.py (and by every regression training run)
REG_TRAIN_CSV = REG_DATA / "train.csv"
REG_CATEGORIES = REG_DATA / "regression_categories.json"


def ensure_regression_data():
    """Build the regression split from DatasetML.csv the first time the app runs (e.g. after a fresh clone)."""
    if not (REG_TRAIN_CSV.exists() and REG_CATEGORIES.exists()):
        if str(ROOT) not in sys.path:
            sys.path.append(str(ROOT))
        from src.regression.preprocess import build_split, save_split
        train, test, categories = build_split()
        save_split(train, test, categories)


ensure_regression_data()
REG_RESULTS = ROOT / "Regression/Results"   # results of the pretrained models (used until main.py has trained a family)
REG_MODELS = PRETRAINED / "regression"      # made by collect-pretrained: <family>/{baseline,tuned}.joblib
# family -> file prefix used in <results>/<family>/<prefix>_comparison.csv etc.
REG_FAMILIES = {"LinearRegression": "linear", "RandomForest": "rf", "XGBoost": "xgboost"}
# written by `python main.py train --task regression` (or the Train page)
REG_DIRS = {
    "models": TRAINED / "regression",
    "results": ROOT / "outputs/tables/regression",
    "images": ROOT / "outputs/figures/regression",
}


def reg_trained_by_script(family):
    """True once main.py has finished training this family (its comparison table and tuned model exist)."""
    prefix = REG_FAMILIES[family]
    new_results = REG_DIRS["results"] / family / f"{prefix}_comparison.csv"
    tuned_models = list((REG_DIRS["models"] / family).glob("*_tuned.joblib"))
    return new_results.exists() and len(tuned_models) > 0


def reg_dir(kind, family):
    """Folder of one family's main.py output (models, results or images)."""
    return REG_DIRS[kind] / family


DEPLOYED_REGRESSOR_FAMILY = "XGBoost"
DEPLOYED_REGRESSOR_NAME = "XGBoost (Tuned)"


def deployed_regressor():
    """The tuned XGBoost from main.py if it has been trained, else the pretrained copy of the one saved by
    Regression/XGBoost/tuned.ipynb. Both are plain XGBRegressors on the same 25 columns, so
    inference.regression_frame works for either."""
    if reg_trained_by_script(DEPLOYED_REGRESSOR_FAMILY):
        return reg_dir("models", DEPLOYED_REGRESSOR_FAMILY) / "xgboost_tuned.joblib"
    return REG_MODELS / DEPLOYED_REGRESSOR_FAMILY / "tuned.joblib"


REG_SELECTION_RULE = "lowest mean CV MAE on the time-based validation folds (the test set was not used to choose)"

# clustering
CLU_DATA = ROOT / "src/clustering/data/X.csv"             # scaled model input (src/clustering/preprocess.py)
CLU_PROFILE_DATA = ROOT / "src/clustering/data/info.csv"  # same rows, original units
CLU_FIGS = ROOT / "Clustering/figs/preprocessing"
CLU_MODELS = PRETRAINED / "clustering"                    # notebook models: <algo>/<algo>_{baseline,tuned}.joblib
CLU_ALGOS = ["kmeans", "agglo", "gmm", "dbscan", "hdbscan"]
# where each kind of output lives: (trained with main.py / the Train page, pretrained notebook run)
CLU_DIRS = {
    "models": (TRAINED / "clustering", PRETRAINED / "clustering"),
    "results": (ROOT / "outputs/tables/clustering", None),
    "figures": (ROOT / "outputs/figures/clustering", ROOT / "Clustering"),
}


def ensure_clustering_data():
    """Build the clustering input from DatasetML.csv the first time the app runs (e.g. after a fresh clone)."""
    if not (CLU_DATA.exists() and CLU_PROFILE_DATA.exists()):
        if str(ROOT) not in sys.path:
            sys.path.append(str(ROOT))
        from src.clustering.preprocess import build_data, save_data
        X, info, scaler = build_data()
        save_data(X, info, scaler)


ensure_clustering_data()


def clu_trained_by_script(algo):
    """True once main.py has finished training this algorithm (comparison table and tuned model exist)."""
    new_results = CLU_DIRS["results"][0] / algo / f"{algo}_comparison.csv"
    new_model = CLU_DIRS["models"][0] / algo / f"{algo}_tuned.joblib"
    return new_results.exists() and new_model.exists()


def clu_dir(kind, algo):
    """Folder of one algorithm: the main.py run if there is one, else the pretrained (notebook) run.
    Figures: <folder>/baseline and <folder>/tuned in both cases."""
    new, old = CLU_DIRS[kind]
    if clu_trained_by_script(algo) or old is None:
        return new / algo
    if kind == "figures":
        return old / algo / "figs"
    return old / algo
CLU_NAMES = {"kmeans": "K-Means", "agglo": "Agglomerative", "gmm": "Gaussian Mixture",
             "dbscan": "DBSCAN", "hdbscan": "HDBSCAN"}

DEPLOYED_CLUSTERER = "kmeans"
DEPLOYED_CLUSTERER_NAME = "K-Means (Tuned)"
CLU_SELECTION_RULE = ("practically tied with Gaussian Mixture on silhouette (0.240 vs 0.243), "
                      "better on Davies-Bouldin and Calinski-Harabasz")

CLUSTER_DESCRIPTIONS = {
    "C0": ("Very plain agency bookings", "No special requests, booked furthest ahead (about 120 days) and the cheapest "
                                         "(€90). Mostly groups and offline travel agents."),
    "C1": ("Plan ahead guests", "Couples staying 3 nights, booked about 80 days ahead, mostly through online travel "
                                "agents. They make the most special requests."),
    "C2": ("Last minute short stays", "Booked about 4 days ahead for 1 night. Has the most repeat guests and "
                                      "corporate bookings, so likely business trips."),
    "C3": ("Large parties", "About 3 guests per booking, the most children and the highest price (€166). "
                            "Likely family holidays."),
}


def deployed_clusterer():
    return clu_dir("models", DEPLOYED_CLUSTERER) / f"{DEPLOYED_CLUSTERER}_tuned.joblib"
